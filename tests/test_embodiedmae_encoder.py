import unittest
from collections import deque
from pathlib import Path
from unittest import mock

import torch
from omegaconf import OmegaConf

from src.behavior.base import Actor
from src.behavior.diffusion import DiffusionPolicy
from src.behavior.fmt import FMTPolicy
from src.dataset.normalizer import LinearNormalizer
from src.eval.vlm_guidance import resolve_policy_depth_contract
from src.models import get_encoder
from src.models.dit_policy_transformer import DitPolicyTransformer
from src.models.embodied_mae import EmbodiedMAEConfig, EmbodiedMAEModel
from src.models.vision import EmbodiedMAEEncoder, _parse_embodiedmae_model_name


def _tiny_embodiedmae_config():
    return EmbodiedMAEConfig(
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        mlp_ratio=2,
        image_size=64,
        patch_size=16,
        decoder_hidden_size=32,
        decoder_num_hidden_layers=1,
        decoder_num_attention_heads=4,
        enable_point_cloud=False,
    )


def _make_tiny_encoder(**kwargs):
    defaults = dict(
        model_name="embodiedmae_small",
        freeze=False,
        device="cpu",
        pretrained=False,
    )
    defaults.update(kwargs)
    with mock.patch(
        "src.models.embodied_mae.get_embodied_mae_preset_config",
        return_value=_tiny_embodiedmae_config(),
    ):
        return EmbodiedMAEEncoder(**defaults)


class EmbodiedMAEEncoderTest(unittest.TestCase):
    def test_parse_model_names(self):
        self.assertEqual(_parse_embodiedmae_model_name("embodiedmae"), ("base", False))
        self.assertEqual(_parse_embodiedmae_model_name("embodiedmae_rgbd"), ("base", True))
        self.assertEqual(_parse_embodiedmae_model_name("embodiedmae_small"), ("small", False))
        self.assertEqual(
            _parse_embodiedmae_model_name("embodiedmae_large_rgbd"), ("large", True)
        )
        with self.assertRaises(ValueError):
            _parse_embodiedmae_model_name("embodiedmae_huge")

    def test_rgb_and_metric_depth_normalization_unified(self):
        encoder = _make_tiny_encoder(
            model_name="embodiedmae_small_rgbd",
            camera_name="front",
            depth_normalization="metric",
            depth_min=0.0,
            depth_max=2.0,
        )
        # RGB in [0, 1] (matching Actor / ResnetEncoder), depth in meters with
        # positive, negative (legacy IsaacGym), out-of-range, inf, and NaN values.
        obs = torch.zeros((1, 4, 64, 64), dtype=torch.float32)
        obs[:, 0] = 0.0
        obs[:, 1] = 0.5
        obs[:, 2] = 1.0
        obs[:, 3, 0, 0] = 0.85
        obs[:, 3, 0, 1] = -0.85
        obs[:, 3, 0, 2] = 5.0
        obs[:, 3, 0, 3] = float("inf")
        obs[:, 3, 0, 4] = float("-inf")
        obs[:, 3, 0, 5] = float("nan")

        rgb, depth = encoder._prepare_inputs(obs)
        torch.testing.assert_close(rgb[:, 0], torch.full((1, 64, 64), -1.0))
        torch.testing.assert_close(rgb[:, 1], torch.zeros((1, 64, 64)))
        torch.testing.assert_close(rgb[:, 2], torch.full((1, 64, 64), 1.0))

        self.assertAlmostEqual(float(depth[0, 0, 0, 0]), 0.85, places=6)
        self.assertAlmostEqual(float(depth[0, 0, 0, 1]), 0.85, places=6)
        self.assertAlmostEqual(float(depth[0, 0, 0, 2]), 2.0, places=6)
        self.assertAlmostEqual(float(depth[0, 0, 0, 3]), 2.0, places=6)
        self.assertAlmostEqual(float(depth[0, 0, 0, 4]), 2.0, places=6)
        self.assertAlmostEqual(float(depth[0, 0, 0, 5]), 0.0, places=6)

    def test_zscore_depth_normalization_matches_resnet_contract(self):
        encoder = _make_tiny_encoder(
            model_name="embodiedmae_small_rgbd",
            camera_name="wrist",
            depth_normalization="zscore",
        )
        obs = torch.zeros((1, 4, 64, 64), dtype=torch.float32)
        obs[:, 3] = 1.5
        with self.assertRaisesRegex(RuntimeError, "not initialized"):
            encoder._prepare_inputs(obs)

        encoder.set_depth_normalizer_stats({"count": 100, "mean": 1.0, "std": 0.25})
        _, depth = encoder._prepare_inputs(obs)
        torch.testing.assert_close(depth, torch.full((1, 1, 64, 64), 2.0))

        restored = _make_tiny_encoder(
            model_name="embodiedmae_small_rgbd",
            camera_name="wrist",
            depth_normalization="zscore",
        )
        restored.load_state_dict(encoder.state_dict())
        self.assertEqual(
            restored.get_depth_normalizer_stats(),
            {"count": 100, "mean": 1.0, "std": 0.25, "M2": 6.25},
        )

    def test_forward_uses_last_hidden_states_and_freezes_unused_modalities(self):
        # RGB-only encoder
        rgb_enc = _make_tiny_encoder(model_name="embodiedmae_small")
        self.assertFalse(rgb_enc.is_rgbd)
        self.assertTrue(
            all(not p.requires_grad for p in rgb_enc.model.pc_embeddings.parameters())
        )
        self.assertTrue(
            all(not p.requires_grad for p in rgb_enc.model.depth_embeddings.parameters())
        )

        x_rgb = torch.rand((2, 3, 64, 64))
        out_rgb = rgb_enc(x_rgb)
        self.assertEqual(tuple(out_rgb.shape), (2, 32))
        out_rgb.sum().backward()
        # Verify gradients flow through ViT encoder layers (using last_hidden_states, not raw .embedding).
        self.assertIsNotNone(rgb_enc.model.encoder.layer[0].attention.attention.query.weight.grad)
        self.assertIsNotNone(rgb_enc.model.rgb_embeddings.embeddings.patchify.weight.grad)

        # RGB-D encoder
        rgbd_enc = _make_tiny_encoder(model_name="embodiedmae_small_rgbd", camera_name="front")
        self.assertTrue(rgbd_enc.is_rgbd)
        self.assertTrue(
            all(not p.requires_grad for p in rgbd_enc.model.pc_embeddings.parameters())
        )
        self.assertTrue(
            all(p.requires_grad for p in rgbd_enc.model.depth_embeddings.parameters())
        )

        x_rgbd = torch.rand((2, 4, 64, 64))
        out_rgbd = rgbd_enc(x_rgbd)
        self.assertEqual(tuple(out_rgbd.shape), (2, 32))
        out_rgbd.sum().backward()
        self.assertIsNotNone(rgbd_enc.model.encoder.layer[0].attention.attention.query.weight.grad)
        self.assertIsNotNone(rgbd_enc.model.rgb_embeddings.embeddings.patchify.weight.grad)
        self.assertIsNotNone(rgbd_enc.model.depth_embeddings.embeddings.patchify.weight.grad)

    def test_input_modality_override_and_non_square_resolution(self):
        # RGB ablation on 4-channel RGBD tensor
        enc_rgb_override = _make_tiny_encoder(
            model_name="embodiedmae_small_rgbd",
            input_modality="rgb",
            camera_name="wrist",
        )
        self.assertFalse(enc_rgb_override.is_rgbd)
        x_rgbd_rect = torch.rand((2, 4, 80, 96))  # 5x6 patches != 4x4 base grid
        out = enc_rgb_override(x_rgbd_rect)
        self.assertEqual(tuple(out.shape), (2, 32))

        # RGBD override on base model name with non-square resolution
        enc_rgbd_override = _make_tiny_encoder(
            model_name="embodiedmae_small",
            input_modality="rgbd",
            camera_name="front",
            feature_aggregation="modality_mean",
        )
        self.assertTrue(enc_rgbd_override.is_rgbd)
        self.assertEqual(enc_rgbd_override.encoding_dim, 64)
        out_mm = enc_rgbd_override(x_rgbd_rect)
        self.assertEqual(tuple(out_mm.shape), (2, 64))

        # RGBD encoder rejects 3-channel input
        with self.assertRaisesRegex(ValueError, "4-channel"):
            enc_rgbd_override(torch.rand((2, 3, 64, 64)))

    def test_attention_aggregation_and_freeze_behavior(self):
        with mock.patch(
            "src.models.embodied_mae.EmbodiedMAEModel.from_pretrained",
            return_value=EmbodiedMAEModel(_tiny_embodiedmae_config()),
        ):
            enc = get_encoder(
                "embodiedmae_small_rgbd",
                device="cpu",
                freeze=True,
                pretrained=True,
                feature_aggregation="attention",
                num_attention_heads=4,
                camera_name="front",
            )
        enc.train(True)
        self.assertFalse(enc.model.training)
        self.assertTrue(enc.attention_pool.training)

        x = torch.rand((2, 4, 64, 64))
        out = enc(x)
        self.assertEqual(tuple(out.shape), (2, 32))
        out.sum().backward()
        self.assertIsNotNone(enc.attention_pool.query.grad)
        self.assertIsNone(enc.model.rgb_embeddings.embeddings.patchify.weight.grad)

        enc.eval()
        for module in enc.modules():
            self.assertFalse(module.training)

    def test_pretrained_falls_back_to_local_files_only_on_network_error(self):
        tiny_model = EmbodiedMAEModel(_tiny_embodiedmae_config())
        calls = []

        def fake_from_pretrained(repo_or_path, **kwargs):
            calls.append((repo_or_path, kwargs))
            if not kwargs.get("local_files_only", False):
                raise OSError("Simulated offline hub error")
            return tiny_model

        with mock.patch(
            "src.models.embodied_mae.EmbodiedMAEModel.from_pretrained",
            side_effect=fake_from_pretrained,
        ):
            enc = get_encoder(
                "embodiedmae_small",
                device="cpu",
                freeze=True,
                pretrained=True,
            )
        self.assertEqual(enc.encoding_dim, 32)
        self.assertEqual(len(calls), 2)
        self.assertFalse(calls[0][1].get("local_files_only", False))
        self.assertTrue(calls[1][1].get("local_files_only", False))

    def test_vision_encoder_yaml_configs_and_depth_contract(self):
        rgb_cfg = OmegaConf.load(Path("src/config/vision_encoder/embodiedmae.yaml"))
        rgbd_cfg = OmegaConf.load(Path("src/config/vision_encoder/embodiedmae_rgbd.yaml"))
        self.assertEqual(rgb_cfg.model, "embodiedmae_base")
        self.assertEqual(rgbd_cfg.model, "embodiedmae_base_rgbd")
        self.assertEqual(rgbd_cfg.depth_normalization, "metric")
        self.assertEqual(
            resolve_policy_depth_contract(
                observation_type="",
                vision_model=rgbd_cfg.model,
                requested="auto",
            ),
            "positive_meters",
        )
        self.assertEqual(
            resolve_policy_depth_contract(
                observation_type="image",
                vision_model=rgb_cfg.model,
                requested="auto",
            ),
            "not_applicable",
        )

    def test_actor_rejects_rgbd_encoder_with_image_observation_type(self):
        cfg = OmegaConf.create(
            {
                "observation_type": "image",
                "robot_state_dim": 16,
                "action_dim": 10,
                "control": {"control_mode": "pos"},
                "data": {"augment_image": False},
                "regularization": {},
                "actor": {
                    "name": "diffusion",
                    "obs_horizon": 1,
                    "pred_horizon": 4,
                    "action_horizon": 2,
                    "predict_past_actions": False,
                    "flatten_obs": True,
                    "projection_dim": 32,
                },
                "vision_encoder": {
                    "model": "embodiedmae_small_rgbd",
                    "freeze": False,
                    "pretrained": False,
                    "input_modality": None,
                },
            }
        )
        with mock.patch(
            "src.models.embodied_mae.get_embodied_mae_preset_config",
            return_value=_tiny_embodiedmae_config(),
        ):
            with self.assertRaisesRegex(ValueError, "requires observation_type='rgbd'"):
                Actor(device="cpu", cfg=cfg)

    def test_actor_rgbd_checkpoint_roundtrip_and_obs_paths(self):
        cfg = OmegaConf.create(
            {
                "observation_type": "rgbd",
                "robot_state_dim": 16,
                "action_dim": 10,
                "control": {"control_mode": "pos"},
                "data": {
                    "augment_image": False,
                    "image_spatial_transform": "legacy-224",
                },
                "regularization": {},
                "actor": {
                    "name": "diffusion",
                    "obs_horizon": 1,
                    "pred_horizon": 4,
                    "action_horizon": 2,
                    "predict_past_actions": False,
                    "flatten_obs": True,
                    "projection_dim": 32,
                },
                "vision_encoder": {
                    "model": "embodiedmae_small_rgbd",
                    "freeze": False,
                    "pretrained": False,
                    "input_modality": None,
                    "feature_aggregation": "mean",
                    "depth_normalization": "metric",
                },
            }
        )
        tiny_cfg = EmbodiedMAEConfig(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            mlp_ratio=2,
            image_size=224,
            patch_size=16,
            decoder_hidden_size=32,
            decoder_num_hidden_layers=1,
            decoder_num_attention_heads=4,
            enable_point_cloud=False,
        )
        with mock.patch(
            "src.models.embodied_mae.get_embodied_mae_preset_config",
            return_value=tiny_cfg,
        ):
            actor = Actor(device="cpu", cfg=cfg)
            normalizer = LinearNormalizer()
            normalizer.fit(
                {
                    "robot_state": torch.randn(4, 16),
                    "action": torch.randn(4, 10),
                }
            )
            actor.set_normalizer(normalizer)
            stats = {
                "wrist": {"count": 10, "mean": 0.2, "std": 0.05, "M2": 0.025},
                "front": {"count": 20, "mean": 1.0, "std": 0.3, "M2": 1.8},
            }
            actor.set_depth_normalizer_stats(stats)

            # Checkpoint roundtrip
            restored = Actor(device="cpu", cfg=cfg)
            restored.load_state_dict(actor.state_dict())
            restored.eval()
            self.assertEqual(restored.get_depth_normalizer_stats()["wrist"]["count"], 10)
            self.assertEqual(restored.get_depth_normalizer_stats()["front"]["count"], 20)

            # Training obs path
            batch = {
                "robot_state": torch.zeros((2, 1, 16)),
                "color_image1": torch.randint(0, 256, (2, 1, 3, 240, 320), dtype=torch.uint8),
                "color_image2": torch.randint(0, 256, (2, 1, 3, 240, 320), dtype=torch.uint8),
                "depth_image1": torch.full((2, 1, 1, 240, 320), 0.25, dtype=torch.float32),
                "depth_image2": torch.full((2, 1, 1, 240, 320), 1.10, dtype=torch.float32),
            }
            nobs_train = restored._training_obs(batch, flatten=True)
            self.assertEqual(tuple(nobs_train.shape), (2, 16 + 2 * 32))

            # Inference obs path
            obs_step = {
                "robot_state": torch.zeros((2, 16)),
                "color_image1": torch.randint(0, 256, (2, 240, 320, 3), dtype=torch.uint8),
                "color_image2": torch.randint(0, 256, (2, 240, 320, 3), dtype=torch.uint8),
                "depth_image1": torch.full((2, 240, 320), 0.25, dtype=torch.float32),
                "depth_image2": torch.full((2, 240, 320), 1.10, dtype=torch.float32),
            }
            nobs_eval = restored._normalized_obs(deque([obs_step]), flatten=True)
            self.assertEqual(tuple(nobs_eval.shape), (2, 16 + 2 * 32))

    def test_dit_yaml_default_is_film_and_backbone_modes(self):
        dit_cfg = OmegaConf.load(Path("src/config/actor/diffusion_model/dit.yaml"))
        self.assertEqual(dit_cfg.visual_cond_mode, "film")

        film_model = DitPolicyTransformer(
            action_dim=10,
            horizon=4,
            conditioning_dim=80,
            hidden_dim=32,
            num_layers=2,
            num_heads=4,
            diffusion_step_embed_dim=16,
            visual_cond_mode="film",
        )
        film_keys = set(film_model.state_dict().keys())
        self.assertFalse(any("cross_attn" in k or "visual_proj" in k for k in film_keys))
        out_film = film_model(
            sample=torch.randn(2, 4, 10),
            timestep=torch.tensor([1, 2]),
            global_cond=torch.randn(2, 80),
        )
        self.assertEqual(tuple(out_film.shape), (2, 4, 10))

        ca_model = DitPolicyTransformer(
            action_dim=10,
            horizon=4,
            conditioning_dim=16,
            hidden_dim=32,
            num_layers=2,
            num_heads=4,
            diffusion_step_embed_dim=16,
            visual_cond_mode="cross_attn",
            visual_token_dim=24,
        )
        ca_keys = set(ca_model.state_dict().keys())
        self.assertTrue(any("cross_attn" in k for k in ca_keys))
        self.assertTrue(any("visual_proj" in k for k in ca_keys))
        with self.assertRaisesRegex(ValueError, "requires `visual_tokens`"):
            ca_model(
                sample=torch.randn(2, 4, 10),
                timestep=torch.tensor([1, 2]),
                global_cond=torch.randn(2, 16),
            )
        out_ca = ca_model(
            sample=torch.randn(2, 4, 10),
            timestep=torch.tensor([1, 2]),
            global_cond=torch.randn(2, 16),
            visual_tokens=torch.randn(2, 12, 24),
        )
        self.assertEqual(tuple(out_ca.shape), (2, 4, 10))

    def _build_cross_attn_policy_cfg(
        self,
        *,
        observation_type="rgbd",
        actor_name="diffusion",
        obs_horizon=1,
        freeze=False,
        backbone_name="dit",
        encoder_model=None,
        visual_cond_mode="cross_attn",
        feature_aggregation="attention",
    ):
        if encoder_model is None:
            encoder_model = (
                "embodiedmae_small_rgbd"
                if observation_type == "rgbd"
                else "embodiedmae_small"
            )
        actor_cfg = {
            "name": actor_name,
            "obs_horizon": obs_horizon,
            "pred_horizon": 4,
            "action_horizon": 2,
            "predict_past_actions": False,
            "flatten_obs": True,
            "projection_dim": 64,
            "loss_fn": "MSELoss",
            "diffusion_model": {
                "name": backbone_name,
                "down_dims": [32, 64],
                "hidden_dim": 32,
                "num_layers": 2,
                "num_heads": 4,
                "dropout": 0.0,
                "diffusion_step_embed_dim": 16,
                "use_positional_encoding": True,
                "use_rope": True,
                "rope_base": 10000.0,
                "visual_cond_mode": visual_cond_mode,
            },
        }
        if actor_name == "diffusion":
            actor_cfg.update(
                {
                    "inference_steps": 2,
                    "num_diffusion_iters": 10,
                    "beta_schedule": "squaredcos_cap_v2",
                    "clip_sample": True,
                    "prediction_type": "epsilon",
                }
            )
        elif actor_name == "fmt":
            actor_cfg.update(
                {
                    "sigma_min": 0.001,
                    "num_integration_steps": 2,
                    "timestep_sampling": "uniform",
                    "timestep_sampling_alpha": 1.0,
                    "timestep_sampling_beta": 1.0,
                    "timestep_sampling_s": 0.999,
                    "integration_method": "euler",
                }
            )
        return OmegaConf.create(
            {
                "observation_type": observation_type,
                "robot_state_dim": 16,
                "action_dim": 10,
                "control": {"control_mode": "pos"},
                "data": {
                    "augment_image": False,
                    "image_spatial_transform": "legacy-224",
                },
                "regularization": {
                    "front_camera_dropout": 0.0,
                    "feature_layernorm": False,
                },
                "actor": actor_cfg,
                "vision_encoder": {
                    "model": encoder_model,
                    "freeze": freeze,
                    "pretrained": False,
                    "input_modality": None,
                    "feature_aggregation": feature_aggregation,
                    "depth_normalization": "metric",
                },
            }
        )

    def test_diffusion_policy_cross_attn_rgb_and_rgbd_train_eval_and_ddp_grad(self):
        tiny_224_cfg = EmbodiedMAEConfig(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            mlp_ratio=2,
            image_size=224,
            patch_size=32,  # 7x7 = 49 tokens/modality for fast CPU test
            decoder_hidden_size=32,
            decoder_num_hidden_layers=1,
            decoder_num_attention_heads=4,
            enable_point_cloud=False,
        )
        for obs_type, obs_horizon, expected_tokens_per_cam in (
            ("image", 1, 49),
            ("rgbd", 1, 98),
            ("rgbd", 2, 98),
        ):
            cfg = self._build_cross_attn_policy_cfg(
                observation_type=obs_type,
                obs_horizon=obs_horizon,
                feature_aggregation="attention",
            )
            with mock.patch(
                "src.models.embodied_mae.get_embodied_mae_preset_config",
                return_value=tiny_224_cfg,
            ):
                policy = DiffusionPolicy(device="cpu", cfg=cfg)
                self.assertEqual(policy.obs_dim, 16 * obs_horizon)
                self.assertEqual(policy.visual_token_dim, 32)
                self.assertIsNone(getattr(policy.encoder1, "attention_pool", None))

                normalizer = LinearNormalizer()
                normalizer.fit(
                    {
                        "robot_state": torch.randn(4, 16),
                        "action": torch.randn(4, 10),
                    }
                )
                policy.set_normalizer(normalizer)
                if obs_type == "rgbd":
                    policy.set_depth_normalizer_stats(
                        {
                            "wrist": {"count": 10, "mean": 0.2, "std": 0.05, "M2": 0.025},
                            "front": {"count": 20, "mean": 1.0, "std": 0.3, "M2": 1.8},
                        }
                    )

                # Verify optimizer parameter split: pretrained ViT in encoder_parameters,
                # cross-attn & camera/time embeddings in actor_parameters.
                actor_param_ids = {id(p) for p in policy.actor_parameters()}
                encoder_param_ids = {id(p) for p in policy.encoder_parameters()}
                self.assertIn(id(policy.visual_camera_embed), actor_param_ids)
                self.assertNotIn(id(policy.visual_camera_embed), encoder_param_ids)
                self.assertIn(
                    id(policy.model.visual_proj[1].weight), actor_param_ids
                )
                self.assertIn(
                    id(policy.encoder1.model.rgb_embeddings.embeddings.patchify.weight),
                    encoder_param_ids,
                )

                batch = {
                    "robot_state": torch.randn(2, obs_horizon, 16),
                    "action": torch.randn(2, 4, 10),
                    "color_image1": torch.randint(
                        0, 256, (2, obs_horizon, 3, 240, 320), dtype=torch.uint8
                    ),
                    "color_image2": torch.randint(
                        0, 256, (2, obs_horizon, 3, 240, 320), dtype=torch.uint8
                    ),
                }
                if obs_type == "rgbd":
                    batch["depth_image1"] = torch.full(
                        (2, obs_horizon, 1, 240, 320), 0.25, dtype=torch.float32
                    )
                    batch["depth_image2"] = torch.full(
                        (2, obs_horizon, 1, 240, 320), 1.10, dtype=torch.float32
                    )

                policy.train()
                obs_cond = policy._training_obs(batch, flatten=True)
                self.assertIsInstance(obs_cond, dict)
                self.assertEqual(tuple(obs_cond["global_cond"].shape), (2, 16 * obs_horizon))
                self.assertEqual(
                    tuple(obs_cond["visual_tokens"].shape),
                    (2, 2 * obs_horizon * expected_tokens_per_cam, 32),
                )

                # Step 0: every trainable param must have a grad tensor (DDP contract).
                opt = torch.optim.AdamW(
                    [p for p in policy.parameters() if p.requires_grad], lr=1e-2
                )
                opt.zero_grad()
                loss0, _ = policy.compute_loss(batch)
                loss0.backward()
                missing_grads = [
                    name
                    for name, p in policy.named_parameters()
                    if p.requires_grad and p.grad is None
                ]
                self.assertEqual(missing_grads, [])
                opt.step()

                # Step 1: after AdaLN gate_ca updates from 0, verify non-zero grads
                # flow all the way into cross-attention, camera embed, and encoders.
                opt.zero_grad()
                loss1, _ = policy.compute_loss(batch)
                loss1.backward()
                self.assertGreater(
                    float(policy.visual_camera_embed.grad.abs().sum()), 0.0
                )
                self.assertGreater(
                    float(policy.model.visual_proj[1].weight.grad.abs().sum()), 0.0
                )
                self.assertGreater(
                    float(
                        policy.encoder1.model.rgb_embeddings.embeddings.patchify.weight.grad.abs().sum()
                    ),
                    0.0,
                )
                if obs_type == "rgbd":
                    self.assertGreater(
                        float(
                            policy.encoder2.model.depth_embeddings.embeddings.patchify.weight.grad.abs().sum()
                        ),
                        0.0,
                    )

                # Checkpoint roundtrip and inference paths
                restored = DiffusionPolicy(device="cpu", cfg=cfg)
                restored.load_state_dict(policy.state_dict())
                restored.eval()
                pred_offline = restored.action_pred(batch)
                self.assertEqual(tuple(pred_offline.shape), (2, 4, 10))
                self.assertTrue(torch.isfinite(pred_offline).all())

                obs_step = {
                    "robot_state": torch.zeros((2, 16)),
                    "color_image1": torch.randint(
                        0, 256, (2, 240, 320, 3), dtype=torch.uint8
                    ),
                    "color_image2": torch.randint(
                        0, 256, (2, 240, 320, 3), dtype=torch.uint8
                    ),
                }
                if obs_type == "rgbd":
                    obs_step["depth_image1"] = torch.full(
                        (2, 240, 320), 0.25, dtype=torch.float32
                    )
                    obs_step["depth_image2"] = torch.full(
                        (2, 240, 320), 1.10, dtype=torch.float32
                    )
                restored.reset()
                act = restored.action(obs_step)
                self.assertEqual(tuple(act.shape), (2, 10))
                self.assertTrue(torch.isfinite(act).all())
                chunk = restored.action_chunk(obs_step)
                self.assertEqual(tuple(chunk.shape), (2, 2, 10))
                self.assertTrue(torch.isfinite(chunk).all())

    def test_fmt_policy_cross_attn_train_and_eval(self):
        tiny_224_cfg = EmbodiedMAEConfig(
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            mlp_ratio=2,
            image_size=224,
            patch_size=32,
            decoder_hidden_size=32,
            decoder_num_hidden_layers=1,
            decoder_num_attention_heads=4,
            enable_point_cloud=False,
        )
        cfg = self._build_cross_attn_policy_cfg(
            observation_type="image",
            actor_name="fmt",
            obs_horizon=1,
        )
        with mock.patch(
            "src.models.embodied_mae.get_embodied_mae_preset_config",
            return_value=tiny_224_cfg,
        ):
            policy = FMTPolicy(device="cpu", cfg=cfg)
            normalizer = LinearNormalizer()
            normalizer.fit(
                {
                    "robot_state": torch.randn(4, 16),
                    "action": torch.randn(4, 10),
                }
            )
            policy.set_normalizer(normalizer)
            batch = {
                "robot_state": torch.randn(2, 1, 16),
                "action": torch.randn(2, 4, 10),
                "color_image1": torch.randint(
                    0, 256, (2, 1, 3, 240, 320), dtype=torch.uint8
                ),
                "color_image2": torch.randint(
                    0, 256, (2, 1, 3, 240, 320), dtype=torch.uint8
                ),
            }
            policy.train()
            loss, _ = policy.compute_loss(batch)
            loss.backward()
            missing_grads = [
                name
                for name, p in policy.named_parameters()
                if p.requires_grad and p.grad is None
            ]
            self.assertEqual(missing_grads, [])

            policy.eval()
            pred = policy.action_pred(batch)
            self.assertEqual(tuple(pred.shape), (2, 4, 10))
            self.assertTrue(torch.isfinite(pred).all())

    def test_cross_attn_validation_errors(self):
        cfg_unet = self._build_cross_attn_policy_cfg(
            observation_type="image",
            backbone_name="unet",
        )
        with self.assertRaisesRegex(ValueError, "actor.diffusion_model.name='dit'"):
            DiffusionPolicy(device="cpu", cfg=cfg_unet)

        cfg_resnet = self._build_cross_attn_policy_cfg(
            observation_type="image",
            encoder_model="resnet18",
        )
        with self.assertRaisesRegex(ValueError, "dense patch tokens"):
            DiffusionPolicy(device="cpu", cfg=cfg_resnet)


if __name__ == "__main__":
    unittest.main()
