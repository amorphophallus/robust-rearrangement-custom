from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from src.behavior.base import (
    Actor,
    model_online_guidance_noise_level,
    model_uses_online_guidance_point,
    online_guidance_point_2d_key,
    validate_annotation_config,
)
from src.common.image_annotations import (
    DEFAULT_GUIDANCE_POINT_COLOR_RGB,
    GUIDANCE_POINT_ALPHA,
    GUIDANCE_POINT_COLOR_MAP,
    draw_guidance_point_on_image,
    draw_guidance_points_on_tensor_batch,
)
from src.common.grasp_axes import (
    draw_grasp_axes_on_tensor_batch,
    project as project_grasp_points,
    render_grasp_axes,
)
from src.common.skills import SKILL_ORDER, SKILL_TO_ONEHOT, skill_onehot_to_ids
from src.common.vision import (
    FrontCameraTransform,
    WristCameraTransform,
    transform_points_hflip,
    transform_points_resized_crop,
    transform_points_vflip,
)
from src.dataset.dataset import ImageDataset, RGBDDataset
from src.dataset.lmdb import (
    EPISODE_INDEX_KEY,
    LMDB_FORMAT_VERSION,
    META_KEY,
    build_frame_specs,
    episode_data_key,
    frame_key,
    json_dumps_bytes,
    open_lmdb_env,
    pack_frame,
    pack_named_arrays,
    validate_online_guidance_lmdb_datasets,
)


def test_eval_online_gp_matches_training_renderer_with_eval_transform():
    from types import SimpleNamespace

    transform = FrontCameraTransform(mode="eval")
    transform.eval()
    actor = SimpleNamespace(
        online_guidance_point_annotation=True,
        online_grasp_axes=False,
        annotate_guidance_point_colored=True,
        camera2_transform=transform,
    )
    actor._transform_front_training_image = Actor._transform_front_training_image.__get__(actor)
    # The dimensions represent two environments and two observation steps.
    points = torch.tensor([[[80., 100.], [90., 101.]], [[100., 102.], [110., 103.]]])
    ids = torch.tensor([[0, 1], [1, 0]])
    images = torch.zeros(4, 4, 240, 320)
    images[:, 3] = 1.2
    obs = [{"guidance_point_2d": points[:, i], "guidance_skill_id": ids[:, i]} for i in range(2)]
    drawn = Actor._transform_front_inference_image(actor, images, obs)
    expected = actor._transform_front_training_image(
        images, {"guidance_point_2d": points, "guidance_skill_id": ids}
    )
    torch.testing.assert_close(drawn, expected)
    assert torch.count_nonzero(drawn[:, :3]) > 0
    torch.testing.assert_close(drawn[:, 3], torch.full((4, 224, 224), 1.2))


def _create_synthetic_lmdb(
    lmdb_path: Path,
    *,
    image_shape=(240, 320),
    image_annotation_mode="none",
    include_guidance_2d: bool = True,
    include_noisy_2d: bool = True,
    all_nan_guidance: bool = False,
) -> Path:
    h, w = image_shape
    n_frames = 6
    rng = np.random.default_rng(123)

    color1 = rng.integers(20, 200, size=(n_frames, h, w, 3), dtype=np.uint8)
    color2 = np.full((n_frames, h, w, 3), 80, dtype=np.uint8)
    depth1 = np.full((n_frames, h, w), 0.75, dtype=np.float32)
    depth2 = np.full((n_frames, h, w), 1.25, dtype=np.float32)

    robot_state = np.zeros((n_frames, 16), dtype=np.float32)
    action_delta = np.zeros((n_frames, 10), dtype=np.float32)
    action_pos = np.zeros((n_frames, 10), dtype=np.float32)
    obs_valid = np.ones((n_frames,), dtype=np.bool_)

    skill = np.zeros((n_frames, len(SKILL_ORDER)), dtype=np.float32)
    skill[0:3] = SKILL_TO_ONEHOT["pick"]
    skill[3:6] = SKILL_TO_ONEHOT["place"]

    if all_nan_guidance:
        gp_2d = np.full((n_frames, 2), np.nan, dtype=np.float32)
        gp_2d_n2 = np.full((n_frames, 2), np.nan, dtype=np.float32)
        gp_2d_n4 = np.full((n_frames, 2), np.nan, dtype=np.float32)
    else:
        gp_2d = np.array(
            [[100.0 + i * 5.0, 90.0 + i * 4.0] for i in range(n_frames)],
            dtype=np.float32,
        )
        gp_2d_n2 = gp_2d + np.array([3.0, -2.0], dtype=np.float32)
        gp_2d_n4 = gp_2d + np.array([-6.0, 5.0], dtype=np.float32)

    lowdim_payload = {
        "robot_state": robot_state,
        "action/delta": action_delta,
        "action/pos": action_pos,
        "obs_valid": obs_valid,
        "skill": skill,
    }
    if include_guidance_2d:
        lowdim_payload["guidance_point_2d"] = gp_2d
    if include_noisy_2d:
        lowdim_payload["guidance_point_2d_n2"] = gp_2d_n2
        lowdim_payload["guidance_point_2d_n4"] = gp_2d_n4

    frame_specs = build_frame_specs(
        {
            "color_image1": color1[0],
            "color_image2": color2[0],
            "depth_image1": depth1[0],
            "depth_image2": depth2[0],
        }
    )
    lowdim_specs = {
        key: {"dtype": str(arr.dtype), "shape": list(arr.shape)}
        for key, arr in lowdim_payload.items()
    }
    meta = {
        "format": "robust_rearrangement_lmdb",
        "format_version": LMDB_FORMAT_VERSION,
        "attrs": {
            "domain": "sim",
            "n_episodes": 1,
            "n_timesteps": n_frames,
            "image_annotation_mode": image_annotation_mode,
        },
        "frame_specs": frame_specs,
        "lowdim_specs": lowdim_specs,
    }
    episode_index = [
        {
            "episode_idx": 0,
            "frame_start": 0,
            "frame_end": n_frames,
            "task": "one_leg",
            "success": 1,
            "env": "FurnitureBench",
        }
    ]

    env = open_lmdb_env(lmdb_path, readonly=False)
    try:
        with env.begin(write=True) as txn:
            txn.put(META_KEY, json_dumps_bytes(meta))
            txn.put(EPISODE_INDEX_KEY, json_dumps_bytes(episode_index))
            txn.put(episode_data_key(0), pack_named_arrays(lowdim_payload))
            for idx in range(n_frames):
                txn.put(
                    frame_key(idx),
                    pack_frame(
                        {
                            "color_image1": color1[idx],
                            "color_image2": color2[idx],
                            "depth_image1": depth1[idx],
                            "depth_image2": depth2[idx],
                        },
                        frame_specs,
                    ),
                )
    finally:
        env.close()
    return lmdb_path


class _RecordingEncoder(nn.Module):
    def __init__(self, encoding_dim: int = 8):
        super().__init__()
        self.encoding_dim = encoding_dim
        self.last_input = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.last_input = x.detach().clone()
        return torch.zeros((x.shape[0], self.encoding_dim), device=x.device, dtype=x.dtype)


class _DummyActor(Actor):
    def _initiate_image_encoder(self, cfg):
        self.freeze_encoder = False
        self.encoder1 = _RecordingEncoder(encoding_dim=8)
        self.encoder2 = _RecordingEncoder(encoding_dim=8)
        self.encoding_dim = 8
        self.encoder1_proj = nn.Identity()
        self.encoder2_proj = nn.Identity()
        skill_dim = self.skill_dim or 0
        self.timestep_obs_dim = cfg.robot_state_dim + skill_dim + 2 * self.encoding_dim

    def _normalized_action(self, nobs: torch.Tensor) -> torch.Tensor:
        return torch.zeros((nobs.shape[0], self.pred_horizon, self.action_dim))

    def compute_loss(self, batch):
        nobs = self._training_obs(batch)
        return nobs.sum(), {}


def _make_actor_cfg(
    *,
    observation_type: str = "rgbd",
    augment_image: bool = True,
    spatial_transform: str = "legacy-224",
    annotate_guidance_point: bool = True,
    annotate_guidance_point_colored: bool = False,
    online_guidance_point_annotation: bool = True,
    online_guidance_noise_level: str = "clean",
    annotate_skill_one_hot: bool = False,
    obs_horizon: int = 1,
):
    return OmegaConf.create(
        {
            "observation_type": observation_type,
            "robot_state_dim": 16,
            "action_dim": 10,
            "skill_dim": len(SKILL_ORDER) if annotate_skill_one_hot else 0,
            "actor": {
                "name": "dummy",
                "obs_horizon": obs_horizon,
                "pred_horizon": 4,
                "action_horizon": 2,
                "predict_past_actions": False,
                "flatten_obs": True,
                "projection_dim": None,
            },
            "control": {"control_mode": "delta"},
            "data": {
                "augment_image": augment_image,
                "image_spatial_transform": spatial_transform,
                "annotate_guidance_point": annotate_guidance_point,
                "annotate_guidance_point_colored": annotate_guidance_point_colored,
                "annotate_grasp": False,
                "annotate_grasp_colored": False,
                "annotate_grasp_part": False,
                "annotate_skill_one_hot": annotate_skill_one_hot,
                "online_guidance_point_annotation": online_guidance_point_annotation,
                "online_guidance_noise_level": online_guidance_noise_level,
            },
            "regularization": {
                "feature_dropout": 0.0,
                "feature_noise": 0.0,
                "feature_layernorm": False,
                "state_noise": 0.0,
                "proprioception_dropout": 0.0,
                "front_camera_dropout": 0.0,
                "vib_front_feature_beta": 0.0,
            },
        }
    )


class OnlineGuidancePointTrainingTest(unittest.TestCase):
    def test_tensor_batch_drawing_matches_opencv_reference_and_preserves_depth(self):
        rng = np.random.default_rng(7)
        h, w = 48, 64
        frames_uint8 = rng.integers(0, 256, size=(6, h, w, 3), dtype=np.uint8)
        depth = rng.uniform(0.2, 2.5, size=(6, 1, h, w)).astype(np.float32)
        points = np.array(
            [
                [20.4, 15.9],     # pick -> cyan
                [40.1, 30.8],     # place -> red
                [0.0, 0.0],       # top-left border clipping
                [w - 1, h - 1],   # bottom-right border clipping
                [np.nan, 10.0],   # missing point -> untouched
                [-0.3, 12.0],     # out-of-bounds negative -> untouched
            ],
            dtype=np.float32,
        )
        skills = ["pick", "place", "screw", "insert", "push", None]
        skill_ids = torch.tensor(
            [SKILL_ORDER.index(s) if s is not None else -1 for s in skills],
            dtype=torch.long,
        )

        # Compare both float [0, 1] RGBD and uint8 RGB against OpenCV reference.
        rgbd_float = torch.cat(
            [
                torch.from_numpy(frames_uint8).permute(0, 3, 1, 2).float() / 255.0,
                torch.from_numpy(depth),
            ],
            dim=1,
        )
        out_rgbd = draw_guidance_points_on_tensor_batch(
            rgbd_float,
            torch.from_numpy(points),
            skill_ids=skill_ids,
            use_skill_color=True,
        )
        # Depth channel must be bit-for-bit untouched.
        torch.testing.assert_close(out_rgbd[:, 3:], torch.from_numpy(depth), atol=0.0, rtol=0.0)

        for idx in range(len(skills)):
            expected = frames_uint8[idx]
            pt = points[idx]
            if np.all(np.isfinite(pt)) and np.floor(pt[0]) >= 0 and np.floor(pt[1]) >= 0:
                expected = draw_guidance_point_on_image(
                    expected, pt, skill=skills[idx], use_skill_color=True
                )
            actual = (
                out_rgbd[idx, :3].permute(1, 2, 0).numpy() * 255.0
            ).round().astype(np.uint8)
            max_diff = int(np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16))))
            # OpenCV LINE_AA clips its anti-aliasing polygon slightly differently
            # right at image corners (0,0)/(W-1,H-1), whereas interior points
            # match within 1/255 rounding and invalid points are exact.
            is_corner = idx in (2, 3)
            tol = 20 if is_corner else (0 if idx in (4, 5) else 1)
            self.assertLessEqual(
                max_diff,
                tol,
                f"Sample {idx} (pt={pt}, skill={skills[idx]}) differed by {max_diff}",
            )
            if is_corner:
                cy, cx = int(pt[1]), int(pt[0])
                center_diff = int(
                    np.max(np.abs(actual[cy, cx].astype(np.int16) - expected[cy, cx].astype(np.int16)))
                )
                self.assertLessEqual(center_diff, 1)

        # Plain (non-colored) mode must always draw default red regardless of skill.
        out_plain = draw_guidance_points_on_tensor_batch(
            rgbd_float[:2, :3],
            torch.from_numpy(points[:2]),
            skill_ids=skill_ids[:2],
            use_skill_color=False,
        )
        for idx in range(2):
            expected = draw_guidance_point_on_image(
                frames_uint8[idx], points[idx], skill=skills[idx], use_skill_color=False
            )
            actual = (
                out_plain[idx].permute(1, 2, 0).numpy() * 255.0
            ).round().astype(np.uint8)
            max_diff = int(np.max(np.abs(actual.astype(np.int16) - expected.astype(np.int16))))
            self.assertLessEqual(max_diff, 1)

    def test_front_camera_random_crop_and_eval_center_crop_track_points_exactly(self):
        # Place a unique landmark impulse in the depth channel (untouched by RGB aug)
        # at (u=165, v=117) in a 240x320 RGB-D frame, then verify transformed_points
        # lands on the exact same pixel after RandomCrop and CenterCrop.
        u_orig, v_orig = 165, 117
        rgbd = torch.zeros((2, 4, 240, 320), dtype=torch.float32)
        rgbd[:, 3, v_orig, u_orig] = 99.0
        pts = torch.tensor([[float(u_orig), float(v_orig)], [float(u_orig), float(v_orig)]])

        # Eval mode: deterministic center crop 240x320 -> 224x224 (top=8, left=48)
        eval_tf = FrontCameraTransform(mode="eval", spatial_transform="legacy-224")
        out_eval, pts_eval = eval_tf.forward_with_points(rgbd, pts)
        self.assertEqual(tuple(out_eval.shape), (2, 4, 224, 224))
        torch.testing.assert_close(
            pts_eval,
            torch.tensor([[u_orig - 48.0, v_orig - 8.0]] * 2),
        )
        u_e, v_e = int(pts_eval[0, 0].item()), int(pts_eval[0, 1].item())
        self.assertEqual(float(out_eval[0, 3, v_e, u_e]), 99.0)

        # Train mode: center_crop(240, 280) + RandomCrop(224, 224) across multiple seeds
        train_tf = FrontCameraTransform(mode="train", spatial_transform="legacy-224")
        observed_crops = set()
        for seed in range(10):
            torch.manual_seed(seed)
            out_train, pts_train = train_tf.forward_with_points(rgbd, pts)
            self.assertEqual(tuple(out_train.shape), (2, 4, 224, 224))
            u_t = int(round(pts_train[0, 0].item()))
            v_t = int(round(pts_train[0, 1].item()))
            observed_crops.add((u_t, v_t))
            self.assertEqual(float(out_train[0, 3, v_t, u_t]), 99.0)
            # Confirm no other depth pixel has the landmark value.
            self.assertEqual(int((out_train[0, 3] == 99.0).sum().item()), 1)
        self.assertGreater(len(observed_crops), 1, "Expected RandomCrop to vary across seeds")

        # Full-frame none mode: coordinates are unchanged.
        none_tf = FrontCameraTransform(mode="train", spatial_transform="none")
        out_none, pts_none = none_tf.forward_with_points(rgbd, pts)
        self.assertEqual(tuple(out_none.shape), (2, 4, 240, 320))
        torch.testing.assert_close(pts_none, pts)

    def test_wrist_camera_resize_and_geometric_point_helpers_track_coordinates(self):
        # Put a bright Gaussian blob centered at (u=160, v=120) in 240x320,
        # resize to 224x224 via WristCameraTransform, and verify transformed point
        # matches the argmax location of the resized blob.
        h, w = 240, 320
        u0, v0 = 210.0, 90.0
        yy, xx = torch.meshgrid(
            torch.arange(h, dtype=torch.float32),
            torch.arange(w, dtype=torch.float32),
            indexing="ij",
        )
        blob = torch.exp(-((xx - u0) ** 2 + (yy - v0) ** 2) / (2.0 * 3.0**2))
        rgb = blob.unsqueeze(0).unsqueeze(0).expand(1, 3, h, w).clone()
        pts = torch.tensor([[u0, v0]], dtype=torch.float32)

        wrist_tf = WristCameraTransform(mode="eval", spatial_transform="legacy-224")
        resized, pts_resized = wrist_tf.forward_with_points(rgb, pts)
        self.assertEqual(tuple(resized.shape), (1, 3, 224, 224))
        flat_idx = int(torch.argmax(resized[0, 0]).item())
        peak_v, peak_u = divmod(flat_idx, 224)
        self.assertAlmostEqual(pts_resized[0, 0].item(), float(peak_u), delta=1.0)
        self.assertAlmostEqual(pts_resized[0, 1].item(), float(peak_v), delta=1.0)

        # Verify resized_crop and flip helpers compose cleanly.
        cropped_resized = TF.resized_crop(
            rgb,
            top=20,
            left=40,
            height=180,
            width=220,
            size=[224, 224],
            antialias=True,
        )
        pts_rc = transform_points_resized_crop(
            pts, top=20, left=40, crop_height=180, crop_width=220, out_size=(224, 224)
        )
        rc_idx = int(torch.argmax(cropped_resized[0, 0]).item())
        rc_v, rc_u = divmod(rc_idx, 224)
        self.assertAlmostEqual(pts_rc[0, 0].item(), float(rc_u), delta=1.0)
        self.assertAlmostEqual(pts_rc[0, 1].item(), float(rc_v), delta=1.0)

        hflipped = transform_points_hflip(torch.tensor([[10.0, 20.0]]), width=100)
        vflipped = transform_points_vflip(torch.tensor([[10.0, 20.0]]), height=80)
        torch.testing.assert_close(hflipped, torch.tensor([[89.0, 20.0]]))
        torch.testing.assert_close(vflipped, torch.tensor([[10.0, 59.0]]))

    def test_target_is_drawn_after_color_jitter_and_gaussian_blur(self):
        # Uniform gray input: after ColorJitter + GaussianBlur, all pixels in the
        # background share one jittered RGB value `bg`. Drawing the target AFTER
        # preprocessing must leave the target center at exact
        # `(1 - 0.5) * bg + 0.5 * target_color` and leave pixels outside radius 2
        # completely unblurred (equal to `bg`).
        cfg = _make_actor_cfg(
            observation_type="rgbd",
            augment_image=True,
            spatial_transform="none",
            annotate_guidance_point=True,
            annotate_guidance_point_colored=True,
            online_guidance_point_annotation=True,
        )
        actor = _DummyActor(device="cpu", cfg=cfg)
        actor.train(True)

        u, v = 120, 95
        batch = {
            "robot_state": torch.zeros((2, 1, 16), dtype=torch.float32),
            "color_image1": torch.full((2, 1, 3, 240, 320), 128, dtype=torch.uint8),
            "color_image2": torch.full((2, 1, 3, 240, 320), 128, dtype=torch.uint8),
            "depth_image1": torch.full((2, 1, 1, 240, 320), 0.5, dtype=torch.float32),
            "depth_image2": torch.full((2, 1, 1, 240, 320), 1.5, dtype=torch.float32),
            "guidance_point_2d": torch.tensor([[[float(u), float(v)]]] * 2),
            "guidance_skill_id": torch.tensor(
                [[SKILL_ORDER.index("pick")], [SKILL_ORDER.index("place")]],
                dtype=torch.long,
            ),
        }
        torch.manual_seed(42)
        actor._training_obs(batch)
        encoded_front = actor.encoder2.last_input
        self.assertIsNotNone(encoded_front)
        self.assertEqual(tuple(encoded_front.shape), (2, 4, 240, 320))

        # Depth channel untouched.
        torch.testing.assert_close(
            encoded_front[:, 3:], torch.full((2, 1, 240, 320), 1.5)
        )

        expected_colors = [
            torch.tensor(GUIDANCE_POINT_COLOR_MAP["pick"], dtype=torch.float32) / 255.0,
            torch.tensor(GUIDANCE_POINT_COLOR_MAP["place"], dtype=torch.float32) / 255.0,
        ]
        for idx, target_color in enumerate(expected_colors):
            bg = encoded_front[idx, :3, 10, 10]
            # Pixel 4px away must match bg (proving GaussianBlur did NOT blur the target).
            torch.testing.assert_close(
                encoded_front[idx, :3, v, u + 4], bg, atol=1e-5, rtol=0.0
            )
            # Center pixel must be exact 50/50 blend of post-jitter bg and pure target color.
            expected_center = (
                bg * (1.0 - GUIDANCE_POINT_ALPHA) + target_color * GUIDANCE_POINT_ALPHA
            )
            torch.testing.assert_close(
                encoded_front[idx, :3, v, u], expected_center, atol=1e-5, rtol=0.0
            )

    def test_config_validation_and_hydra_defaults(self):
        config_dir = str(Path(__file__).resolve().parents[1] / "src" / "config")
        with initialize_config_dir(version_base=None, config_dir=config_dir):
            cfg = compose(config_name="base", overrides=["+experiment=rgbd/dit", "task=one_leg", "randomness=med", "wandb.project=test"])
        self.assertFalse(model_uses_online_guidance_point(cfg))
        self.assertEqual(model_online_guidance_noise_level(cfg), "clean")
        self.assertEqual(online_guidance_point_2d_key(cfg), "guidance_point_2d")

        # Online rendering needs exactly one target mode.
        bad_cfg = _make_actor_cfg(
            annotate_guidance_point=False,
            online_guidance_point_annotation=True,
        )
        with self.assertRaisesRegex(ValueError, "requires a guidance point or grasp"):
            validate_annotation_config(bad_cfg)

        grasp_cfg = _make_actor_cfg(
            annotate_guidance_point=True,
            online_guidance_point_annotation=True,
        )
        grasp_cfg.data.annotate_grasp_part = True
        with self.assertRaisesRegex(ValueError, "Select one online annotation mode"):
            validate_annotation_config(grasp_cfg)
        grasp_cfg.data.annotate_guidance_point = False
        validate_annotation_config(grasp_cfg)
        grasp_cfg.data.annotate_grasp_colored = True
        grasp_cfg.data.annotate_guidance_point_colored = True
        validate_annotation_config(grasp_cfg)

        # noise level != clean with online=false -> rejected
        noise_cfg = _make_actor_cfg(
            annotate_guidance_point=True,
            online_guidance_point_annotation=False,
            online_guidance_noise_level="n2",
        )
        with self.assertRaisesRegex(ValueError, "requires data.online_guidance_point_annotation=true"):
            validate_annotation_config(noise_cfg)

        # invalid noise level -> rejected
        invalid_noise_cfg = _make_actor_cfg(
            annotate_guidance_point=True,
            online_guidance_point_annotation=True,
            online_guidance_noise_level="n99",
        )
        with self.assertRaisesRegex(ValueError, "Unsupported data.online_guidance_noise_level"):
            validate_annotation_config(invalid_noise_cfg)

    def test_online_grasp_axes_match_the_renderer_on_the_actual_random_crop(self):
        image = torch.full((1, 4, 240, 320), 80.0 / 255)
        image[:, 3] = torch.arange(320) / 320.0
        k = np.array([[180, 0, 160], [0, 180, 120], [0, 0, 1]], dtype=np.float32)
        pose = np.eye(4, dtype=np.float32)
        pose[2, 3] = 0.7
        batch = {
            "guidance_point_2d": torch.tensor([[[160., 120.]]]),
            "guidance_skill_id": torch.tensor([[SKILL_ORDER.index("pick")]]),
            "guidance_point": torch.tensor([[[0., 0., 0.7]]]),
            "guidance_pose": torch.from_numpy(pose)[None, None],
            "front_camera_intrinsics": torch.from_numpy(k)[None, None],
            "front_camera_robot_base_to_camera": torch.eye(4)[None, None],
        }
        for colored in (False, True):
            cfg = _make_actor_cfg(annotate_guidance_point=False)
            cfg.data.annotate_grasp_part = True
            cfg.data.annotate_grasp_colored = colored
            cfg.data.annotate_guidance_point_colored = colored
            validate_annotation_config(cfg)
            actor = _DummyActor(device="cpu", cfg=cfg).train(True)
            actor.camera2_transform.rgb_augment = nn.Identity()
            with patch("src.common.vision.transforms.RandomCrop.get_params", return_value=(4, 16, 224, 224)):
                final = actor._transform_front_training_image(image, batch)
            # The legacy pre-crop removes 20 pixels at left before random crop.
            expected_k = k.copy()
            expected_k[:2, 2] -= [36, 4]
            background = np.full((224, 224, 3), 80, dtype=np.uint8)
            expected = render_grasp_axes(
                background, {"guidance_point": [0., 0., 0.7], "guidance_pose": pose},
                {"intrinsics": expected_k, "robot_base_to_camera": np.eye(4)},
                [124, 116], "pick", colored,
            )
            self.assertGreater(np.any(expected != background, axis=-1).sum(), 27)
            actual = final[0, :3].mul(255).round().byte().permute(1, 2, 0).numpy()
            expected_mask = np.any(expected != background, axis=-1)
            actual_mask = np.any(actual != background, axis=-1)
            union = int(np.logical_or(expected_mask, actual_mask).sum())
            iou = int(np.logical_and(expected_mask, actual_mask).sum()) / max(union, 1)
            diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
            core = np.max(np.abs(expected.astype(np.int16) - background.astype(np.int16)), axis=-1) > 80
            self.assertGreaterEqual(iou, 0.85, f"colored={colored} mask IoU too low: {iou:.3f}")
            self.assertLessEqual(float(diff.mean()), 0.05)
            self.assertLessEqual(float(diff[core].mean()), 10.0)
            # Center GP pixel matches OpenCV reference within 1/255 rounding.
            self.assertLessEqual(int(diff[116, 124].max()), 1)
            # Pixels outside the drawn marker remain untouched.
            outside = ~np.logical_or(expected_mask, actual_mask)
            np.testing.assert_array_equal(actual[outside], background[outside])
            torch.testing.assert_close(final[:, 3], image[:, 3, 4:228, 36:260], rtol=0, atol=0)

    def test_online_grasp_axes_tensor_renderer_covers_all_geometry_branches_without_opencv(self):
        import math

        def _rot_x(a):
            c, s = math.cos(a), math.sin(a)
            return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)

        def _rot_y(a):
            c, s = math.cos(a), math.sin(a)
            return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)

        def _rot_z(a):
            c, s = math.cos(a), math.sin(a)
            return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)

        def _pose(R, t):
            P = np.eye(4, dtype=np.float32)
            P[:3, :3] = R
            P[:3, 3] = t
            return P

        K = np.array([[220.0, 0.0, 112.0], [0.0, 220.0, 112.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        E = np.eye(4, dtype=np.float32)
        cases = [
            ("angled", np.array([0.0, 0.0, 0.7], np.float32), _pose(_rot_x(0.6) @ _rot_y(0.5) @ _rot_z(0.4), [0, 0, 0.7])),
            ("near_away", np.array([0.0, 0.0, 0.7], np.float32), _pose(np.eye(3, dtype=np.float32), [0, 0, 0.7])),
            ("near_toward", np.array([0.0, 0.0, 0.7], np.float32), _pose(_rot_x(math.pi), [0, 0, 0.7])),
            ("overlap_2", np.array([0.0, 0.0, 0.7], np.float32), _pose(_rot_y(math.radians(48.0)) @ _rot_x(math.radians(82.0)), [0, 0, 0.7])),
            ("clipped", np.array([0.33, 0.0, 0.7], np.float32), _pose(_rot_x(0.4) @ _rot_y(0.3), [0.33, 0, 0.7])),
            ("near_2", np.array([0.0, 0.0, 3.0], np.float32), _pose(_rot_x(0.3) @ _rot_y(0.2), [0, 0, 3.0])),
            ("nan_geom", np.array([np.nan, 0.0, 0.7], np.float32), _pose(np.eye(3, dtype=np.float32), [0, 0, 0.7])),
            ("oob_pixel", np.array([0.0, 0.0, 0.7], np.float32), _pose(np.eye(3, dtype=np.float32), [0, 0, 0.7])),
        ]

        N = len(cases)
        rng = np.random.default_rng(17)
        bg_u8 = rng.integers(30, 180, size=(N, 224, 224, 3), dtype=np.uint8)
        depth = rng.uniform(0.3, 2.0, size=(N, 1, 224, 224)).astype(np.float32)
        rgbd = torch.cat(
            (torch.from_numpy(bg_u8).permute(0, 3, 1, 2).float() / 255.0, torch.from_numpy(depth)),
            dim=1,
        )
        pts_3d = np.stack([c[1] for c in cases])
        poses = np.stack([c[2] for c in cases])
        Ks = np.repeat(K[None], N, axis=0)
        Es = np.repeat(E[None], N, axis=0)
        pts_2d = np.zeros((N, 2), dtype=np.float32)
        for i, (name, pt, _) in enumerate(cases):
            if name == "oob_pixel":
                pts_2d[i] = [-4.0, 50.0]
            elif name == "nan_geom":
                pts_2d[i] = [112.0, 112.0]
            else:
                uv, _ = project_grasp_points(pt[None], {"intrinsics": K, "transform": E})
                pts_2d[i] = uv[0]

        geom = {
            "guidance_point": torch.from_numpy(pts_3d),
            "guidance_pose": torch.from_numpy(poses),
            "front_camera_intrinsics": torch.from_numpy(Ks),
            "front_camera_robot_base_to_camera": torch.from_numpy(Es),
        }
        pts_2d_t = torch.from_numpy(pts_2d)
        shifts_t = torch.zeros((N, 2), dtype=torch.float32)
        skill_ids = torch.tensor([i % len(SKILL_ORDER) for i in range(N)], dtype=torch.long)

        # Must run entirely in PyTorch without calling OpenCV `render_grasp_axes`.
        with patch("src.common.grasp_axes.render_grasp_axes", side_effect=AssertionError("CPU OpenCV path should not run")):
            out_cpu = draw_grasp_axes_on_tensor_batch(rgbd, pts_2d_t, geom, shifts_t, skill_ids)

        torch.testing.assert_close(out_cpu[:, 3:], rgbd[:, 3:], rtol=0, atol=0)
        for i, (name, pt, pose) in enumerate(cases):
            actual = out_cpu[i, :3].mul(255).round().byte().permute(1, 2, 0).numpy()
            if name == "oob_pixel":
                np.testing.assert_array_equal(actual, bg_u8[i])
                continue
            cal = {"intrinsics": K, "robot_base_to_camera": E} if np.isfinite(pt).all() else None
            expected = render_grasp_axes(
                bg_u8[i], {"guidance_point": pt, "guidance_pose": pose},
                cal, pts_2d[i], SKILL_ORDER[i % len(SKILL_ORDER)], colored=True,
            )
            m_exp = np.any(expected != bg_u8[i], axis=-1)
            m_act = np.any(actual != bg_u8[i], axis=-1)
            iou = int(np.logical_and(m_exp, m_act).sum()) / max(int(np.logical_or(m_exp, m_act).sum()), 1)
            diff = np.abs(actual.astype(np.int16) - expected.astype(np.int16))
            self.assertGreaterEqual(iou, 0.85, f"{name}: mask IoU {iou:.3f}")
            self.assertLessEqual(float(diff.mean()), 0.05, f"{name}: full MAE {diff.mean():.4f}")

        # Verify uint8 RGB and bfloat16 RGBD preserve dtype and produce finite outputs.
        rgb_u8_t = torch.from_numpy(bg_u8[:2]).permute(0, 3, 1, 2).contiguous()
        geom_2 = {k: v[:2] for k, v in geom.items()}
        out_u8 = draw_grasp_axes_on_tensor_batch(rgb_u8_t, pts_2d_t[:2], geom_2, shifts_t[:2], None)
        self.assertEqual(out_u8.dtype, torch.uint8)
        self.assertGreater(int((out_u8 != rgb_u8_t).sum().item()), 50)

        out_bf16 = draw_grasp_axes_on_tensor_batch(rgbd[:2].to(torch.bfloat16), pts_2d_t[:2], geom_2, shifts_t[:2], skill_ids[:2])
        self.assertEqual(out_bf16.dtype, torch.bfloat16)
        torch.testing.assert_close(out_bf16[:, 3:], rgbd[:2, 3:].to(torch.bfloat16), rtol=0, atol=0)

        if torch.cuda.is_available():
            geom_cuda = {k: v.cuda() for k, v in geom.items()}
            out_cuda = draw_grasp_axes_on_tensor_batch(
                rgbd.cuda(), pts_2d_t.cuda(), geom_cuda, shifts_t.cuda(), skill_ids.cuda()
            )
            torch.testing.assert_close(out_cuda.cpu(), out_cpu, atol=1e-4, rtol=0.0)

    def test_online_grasp_rejects_lmdb_without_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _create_synthetic_lmdb(Path(directory) / "raw.lmdb")
            with self.assertRaisesRegex(ValueError, "Online grasp axes require guidance_point"):
                validate_online_guidance_lmdb_datasets(path, require_grasp_axes=True)

    def test_lmdb_validation_and_end_to_end_datasets_for_rgbd_and_image(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            raw_lmdb = _create_synthetic_lmdb(
                tmp_path / "raw_none.lmdb",
                image_shape=(240, 320),
                image_annotation_mode="none",
            )
            baked_lmdb = _create_synthetic_lmdb(
                tmp_path / "baked.lmdb",
                image_shape=(240, 320),
                image_annotation_mode="guidance-point-colored",
            )
            missing_2d_lmdb = _create_synthetic_lmdb(
                tmp_path / "missing_2d.lmdb",
                image_shape=(240, 320),
                image_annotation_mode="none",
                include_guidance_2d=False,
            )

            # Reject pre-baked LMDB (prevents double annotation).
            with self.assertRaisesRegex(ValueError, "image_annotation_mode"):
                validate_online_guidance_lmdb_datasets([raw_lmdb, baked_lmdb])

            # Reject LMDB missing guidance_point_2d.
            with self.assertRaisesRegex(ValueError, "guidance_point_2d"):
                validate_online_guidance_lmdb_datasets(missing_2d_lmdb)

            # Accept raw unannotated LMDB for clean, n2, and n4.
            for key in ("guidance_point_2d", "guidance_point_2d_n2", "guidance_point_2d_n4"):
                summary = validate_online_guidance_lmdb_datasets(
                    [raw_lmdb], guidance_point_key=key, require_skill=True
                )
                self.assertEqual(summary[str(raw_lmdb)]["guidance_point_key"], key)

            # RGBDDataset with online colored guidance point + noisy n2 + obs_horizon=2,
            # WITHOUT skill one-hot input.
            rgbd_ds = RGBDDataset(
                dataset_paths=[raw_lmdb],
                pred_horizon=4,
                obs_horizon=2,
                action_horizon=2,
                load_into_memory=False,
                include_skill_input=False,
                load_skill_metadata=True,
                load_guidance_point_2d=True,
                guidance_point_2d_key="guidance_point_2d_n2",
                include_guidance_skill_id=True,
            )
            self.assertTrue(rgbd_ds.has_finite_guidance_point_2d)
            self.assertNotIn("guidance_point_2d", rgbd_ds.normalizer.keys())
            self.assertNotIn("guidance_skill_id", rgbd_ds.normalizer.keys())
            self.assertNotIn("skill", rgbd_ds.normalizer.keys())

            sample = rgbd_ds[0]
            self.assertEqual(tuple(sample["guidance_point_2d"].shape), (2, 2))
            self.assertEqual(tuple(sample["guidance_skill_id"].shape), (2,))
            self.assertEqual(int(sample["guidance_skill_id"][0].item()), SKILL_ORDER.index("pick"))
            # Verify n2 offset (+3, -2) was actually loaded.
            torch.testing.assert_close(
                sample["guidance_point_2d"][0], torch.tensor([103.0, 88.0])
            )

            # Run through Actor in both train and eval mode with RandomCrop / CenterCrop.
            cfg = _make_actor_cfg(
                observation_type="rgbd",
                augment_image=True,
                spatial_transform="legacy-224",
                annotate_guidance_point=True,
                annotate_guidance_point_colored=True,
                online_guidance_point_annotation=True,
                online_guidance_noise_level="n2",
                obs_horizon=2,
            )
            actor = _DummyActor(device="cpu", cfg=cfg)
            batch = {
                key: value.unsqueeze(0)
                for key, value in sample.items()
                if torch.is_tensor(value)
            }
            actor.train(True)
            nobs_train = actor._training_obs(batch)
            self.assertEqual(tuple(actor.encoder2.last_input.shape), (2, 4, 224, 224))
            self.assertTrue(torch.isfinite(nobs_train).all())

            # Eval mode (validation path) must draw at exact center-cropped coordinates:
            # (103 - 48, 88 - 8) = (55, 80) with cyan pick color.
            actor.eval()
            actor._training_obs(batch)
            val_front = actor.encoder2.last_input[0, :3]
            bg = torch.full((3,), 80.0 / 255.0)
            pick_cyan = torch.tensor(GUIDANCE_POINT_COLOR_MAP["pick"], dtype=torch.float32) / 255.0
            expected_px = bg * (1.0 - GUIDANCE_POINT_ALPHA) + pick_cyan * GUIDANCE_POINT_ALPHA
            torch.testing.assert_close(val_front[:, 80, 55], expected_px, atol=1e-5, rtol=0.0)
            torch.testing.assert_close(val_front[:, 10, 10], bg, atol=1e-5, rtol=0.0)

            # ImageDataset (RGB-only) can also consume the same raw RGB-D LMDB!
            img_ds = ImageDataset(
                dataset_paths=[raw_lmdb],
                pred_horizon=4,
                obs_horizon=1,
                action_horizon=2,
                load_into_memory=False,
                include_skill_input=False,
                load_skill_metadata=True,
                load_guidance_point_2d=True,
                guidance_point_2d_key="guidance_point_2d",
                include_guidance_skill_id=False,
            )
            img_sample = img_ds[0]
            img_cfg = _make_actor_cfg(
                observation_type="image",
                augment_image=False,
                spatial_transform="legacy-224",
                annotate_guidance_point=True,
                annotate_guidance_point_colored=False,
                online_guidance_point_annotation=True,
                obs_horizon=1,
            )
            img_actor = _DummyActor(device="cpu", cfg=img_cfg)
            img_actor.eval()
            img_batch = {
                key: value.unsqueeze(0)
                for key, value in img_sample.items()
                if torch.is_tensor(value)
            }
            img_actor._training_obs(img_batch)
            img_front = img_actor.encoder2.last_input[0]
            self.assertEqual(tuple(img_front.shape), (3, 224, 224))
            # (100 - 48, 90 - 8) = (52, 82) with default red color.
            red = torch.tensor(DEFAULT_GUIDANCE_POINT_COLOR_RGB, dtype=torch.float32) / 255.0
            expected_red = bg * (1.0 - GUIDANCE_POINT_ALPHA) + red * GUIDANCE_POINT_ALPHA
            torch.testing.assert_close(img_front[:, 82, 52], expected_red, atol=1e-5, rtol=0.0)

    def test_skill_onehot_to_ids_handles_active_and_zero_rows(self):
        arr = np.vstack(
            [
                SKILL_TO_ONEHOT["pick"],
                np.zeros(len(SKILL_ORDER), dtype=np.float32),
                SKILL_TO_ONEHOT["screw"],
            ]
        )
        ids = skill_onehot_to_ids(arr)
        np.testing.assert_array_equal(
            ids, [SKILL_ORDER.index("pick"), -1, SKILL_ORDER.index("screw")]
        )


if __name__ == "__main__":
    unittest.main()

