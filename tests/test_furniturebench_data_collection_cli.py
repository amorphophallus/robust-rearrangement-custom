import pickle
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.data_processing.process_pickles import process_pickle_file
from scripts.data_collection.collect_furniturebench import (
    evaluation_environment,
    saved_success_pickles,
)


ROOT = Path(__file__).resolve().parents[1]


class FurnitureBenchDataCollectionCliTest(unittest.TestCase):
    def test_collection_subprocess_uses_requested_data_root(self):
        requested = Path("/tmp/furniturebench-production-root")
        self.assertEqual(evaluation_environment(requested)["DATA_DIR_RAW"], str(requested))

    def test_saved_success_pickles_ignores_failure_and_other_files(self):
        with TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "success").mkdir()
            (root / "failure").mkdir()
            (root / "success" / "a.pkl").touch()
            (root / "success" / "b.pkl.xz").touch()
            (root / "success" / "notes.txt").touch()
            (root / "failure" / "c.pkl").touch()
            self.assertEqual(
                [path.name for path in saved_success_pickles(root)],
                ["a.pkl", "b.pkl.xz"],
            )

    def test_collect_dry_run_supports_camera_preset_and_full_frame_flag(self):
        command = [
            sys.executable,
            str(ROOT / "scripts/data_collection/collect_furniturebench.py"),
            "--tasks",
            "one_leg",
            "--target-successes",
            "1",
            "--annotation-source",
            "scripted",
            "--output-suffix",
            "unit-test-clean-raw",
            "--base-seed",
            "20901000",
            "--preserve-full-frame-images",
            "--dry-run",
        ]
        result = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
        output = result.stdout
        self.assertIn("--sim-front-camera-preset locked_20260910", output)
        self.assertIn("--preserve-full-frame-images", output)
        self.assertIn("preserve_full_frame_images=True", output)
        self.assertNotIn("--guidance-point-on-image", output)

    def test_collect_dry_run_records_metadata_without_mutating_images(self):
        command = [
            sys.executable,
            str(ROOT / "scripts/data_collection/collect_furniturebench.py"),
            "--tasks",
            "one_leg",
            "--target-successes",
            "1",
            "--annotation-source",
            "scripted",
            "--output-suffix",
            "unit-test-clean-raw",
            "--base-seed",
            "20901000",
            "--dry-run",
        ]
        result = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
        output = result.stdout
        self.assertIn("--annotate-skill", output)
        self.assertIn("--enable-annotation-verify", output)
        self.assertIn("--annotation-source scripted", output)
        self.assertIn("--seed 20901000", output)
        self.assertIn("simulator_seed=20901000", output)
        self.assertIn("saved_image_annotation_mode=none", output)
        self.assertNotIn("--guidance-point-on-image", output)
        self.assertNotIn("--grasp-annotation-on-image", output)
        self.assertNotIn("--grasp-part-annotate", output)
        self.assertNotIn("--skill-on-image", output)

    def test_lmdb_dry_run_requires_explicit_offline_annotation(self):
        command = [
            sys.executable,
            str(ROOT / "scripts/data_collection/process_furniturebench_pickles_to_lmdb.py"),
            "--tasks",
            "one_leg",
            "--input-suffix",
            "clean-raw",
            "--output-suffix",
            "annotated-lmdb",
            "--image-annotation-mode",
            "guidance-point",
            "--annotation-source",
            "scripted",
            "--episodes-per-task",
            "1",
            "--dry-run",
        ]
        result = subprocess.run(command, cwd=ROOT, check=True, text=True, capture_output=True)
        self.assertIn("source_pickle_image_annotation_mode=none", result.stdout)
        self.assertIn("lmdb_image_annotation_mode=guidance-point", result.stdout)
        self.assertIn("--image-annotation-mode guidance-point", result.stdout)
        self.assertIn("--require-source-image-annotation-mode none", result.stdout)
        self.assertIn("--annotation-source scripted", result.stdout)

    def test_lmdb_processing_rejects_collection_annotated_source(self):
        with TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "contaminated.pkl"
            with path.open("wb") as stream:
                pickle.dump({"image_annotation_mode": "guidance-point"}, stream)
            with self.assertRaisesRegex(ValueError, "expected source image_annotation_mode='none'"):
                process_pickle_file(
                    path,
                    noop_threshold=0.0,
                    required_source_image_annotation_mode="none",
                )

    def test_no_condition_keeps_geometry_aligned_to_stored_front_pixels(self):
        rgb = np.arange(8 * 10 * 3, dtype=np.uint8).reshape(8, 10, 3)
        depth = np.ones((8, 10), dtype=np.float32)
        pose = np.eye(4, dtype=np.float32)
        pose[2, 3] = 1
        intrinsics = np.array([[8, 0, 5], [0, 8, 4], [0, 0, 1]], dtype=np.float32)
        corners = np.array([[4, 3], [6, 3], [6, 5], [4, 5]], dtype=np.float32)
        observation = {
            "color_image1": rgb,
            "color_image2": rgb,
            "depth_image1": depth,
            "depth_image2": depth,
            "robot_state": [0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0.08],
            "skill": "pick",
            "guidance_point": [0, 0, 1],
            "guidance_point_2d": {"color_image2": [5, 4]},
            "guidance_pose": pose,
            "guidance_gripper_width": 0.04,
            "grasp_annotation_2d": {"color_image2": {"center": [5, 4], "corners": corners}},
        }
        trajectory = {
            "task": "one_leg",
            "success": True,
            "annotation_source": "scripted",
            "image_annotation_mode": "none",
            "observations": [observation, {k: v for k, v in observation.items()
                                          if not k.startswith(("guidance_", "grasp_"))}],
            "actions": [[0, 0, 0, 0, 0, 0, 1, -1]] * 2,
            "camera_info": {"front_camera": {
                "intrinsics": intrinsics, "robot_base_to_camera": np.eye(4),
            }},
        }
        converted = process_pickle_file(
            Path("test.pkl"), 0, calculate_pos_action_from_delta=True, image_size=6,
            required_source_image_annotation_mode="none", required_annotation_source="scripted",
            trajectory_data=trajectory,
        )
        np.testing.assert_array_equal(converted["color_image2"][0], rgb[1:7, 2:8])
        np.testing.assert_array_equal(converted["guidance_point"][0], [0, 0, 1])
        np.testing.assert_array_equal(converted["guidance_point_2d"][0], [3, 3])
        np.testing.assert_array_equal(converted["guidance_pose"][0], pose)
        np.testing.assert_array_equal(converted["grasp_center_2d"][0], [3, 3])
        np.testing.assert_array_equal(converted["grasp_corners_2d"][0], corners - [2, 1])
        np.testing.assert_array_equal(converted["front_camera_intrinsics"][0, :2, 2], [3, 3])
        self.assertAlmostEqual(float(converted["guidance_gripper_width"][0]), 0.04)
        self.assertTrue(np.isnan(converted["guidance_pose"][1]).all())


if __name__ == "__main__":
    unittest.main()
