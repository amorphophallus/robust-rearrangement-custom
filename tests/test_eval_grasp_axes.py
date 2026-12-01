from unittest import TestCase

import numpy as np
import torch
from omegaconf import OmegaConf

from src.behavior.base import model_uses_grasp_axes
from src.common.grasp_axes import render_grasp_axes
from src.data_collection.pickle_contract import center_crop_camera_calibration
from src.eval.rollout import _draw_grasp_part_annotations_for_all_envs
from src.eval.skill_annotation_util import project_3d_to_2d


class GraspAxesPolicyPixelsTest(TestCase):
    def test_mode_comes_from_checkpoint_lmdb_contract(self):
        for mode in ("grasp-axes-all", "grasp-axes-all-colored"):
            cfg = OmegaConf.create({"data": {"required_lmdb_attrs": {
                "image_annotation_mode": mode,
            }}})
            self.assertTrue(model_uses_grasp_axes(cfg))
        cfg.data.required_lmdb_attrs.image_annotation_mode = "grasp-part"
        self.assertFalse(model_uses_grasp_axes(cfg))

    def test_all_skill_phases_match_final_crop_renderer(self):
        calibration = {
            "image_size": np.array([320, 240], dtype=np.int32),
            "intrinsics": np.array([[200., 0., 160.], [0., 200., 120.],
                                     [0., 0., 1.]], dtype=np.float32),
            "robot_base_to_camera": np.eye(4, dtype=np.float32),
        }
        pose = np.eye(4, dtype=np.float32)
        pose[:3, 3] = (0., 0., 1.)
        point = pose[:3, 3].copy()
        cropped_calibration = center_crop_camera_calibration(calibration, 224)
        pixel = project_3d_to_2d(point, cropped_calibration)
        raw = np.zeros((240, 320, 3), dtype=np.uint8)

        for skill in ("pick", "place", "screw", "push", "insert"):
            for colored in (False, True):
                bundle = {
                    "skill": skill,
                    "guidance_point": point,
                    "guidance_point_clean": point,
                    "guidance_pose": pose,
                    "guidance_pose_clean": pose,
                    "camera_info": {"color_image2": calibration},
                }
                obs = {
                    "color_image2": torch.from_numpy(raw[None].copy()),
                    "color_image1": torch.from_numpy(raw[None].copy()),
                }
                _draw_grasp_part_annotations_for_all_envs(
                    obs, [bundle], annotate_wrist_camera=True,
                    grasp_annotation_colored=colored, grasp_axes_mode=True,
                )
                expected = render_grasp_axes(
                    raw[8:232, 48:272], bundle, cropped_calibration,
                    pixel, skill, colored,
                )
                np.testing.assert_array_equal(
                    obs["color_image2"][0, 8:232, 48:272].numpy(), expected,
                )
                self.assertGreater(np.count_nonzero(expected), 0)
                np.testing.assert_array_equal(obs["color_image1"][0].numpy(), raw)
                np.testing.assert_array_equal(obs["color_image2"][0, :8].numpy(), raw[:8])
