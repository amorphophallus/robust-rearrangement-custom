from types import SimpleNamespace
from unittest import TestCase, mock

from src.eval import rollout as rollout_module


class GraspPartPolicyAnnotationTest(TestCase):
    def test_policy_pixels_do_not_require_saved_pickle_markers(self):
        """The checkpoint's grasp-part input must be independent of CLI save flags."""
        seen = {}

        class StopAfterPolicyAnnotation(Exception):
            pass

        def capture_policy_annotation(*args, **kwargs):
            seen.update(kwargs)
            raise StopAfterPolicyAnnotation

        patches = [
            mock.patch.object(rollout_module, "normalizer_expects_binary_gripper_width", return_value=False),
            mock.patch.object(rollout_module, "reset_skill_annotator"),
            mock.patch.object(
                rollout_module,
                "get_annotation_bundle_all_envs",
                return_value=[{"skill": "pick"}],
            ),
            mock.patch.object(rollout_module, "_apply_policy_visual_annotations", side_effect=capture_policy_annotation),
        ]
        patches.extend(
            mock.patch.object(rollout_module, name)
            for name in ("resize_image", "resize_crop_image", "resize_depth", "resize_crop_depth")
        )
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

        env = SimpleNamespace(num_envs=1, reset=lambda: {})
        actor = SimpleNamespace(normalizer=None, reset=lambda: None)
        with self.assertRaises(StopAfterPolicyAnnotation):
            rollout_module.rollout(
                env,
                actor,
                rollout_max_steps=1,
                annotate_skill=True,
                grasp_part_annotate=False,
                model_grasp_part_annotate=True,
                annotation_source="scripted",
            )

        self.assertTrue(seen["grasp_part_annotate"])
        self.assertEqual(
            rollout_module._saved_pickle_image_annotation_mode(
                guidance_point_on_image=False,
                grasp_annotation_on_image=False,
                grasp_part_annotate=False,
                guidance_point_colored=False,
                grasp_annotation_colored=False,
                skill_on_image=False,
            ),
            "none",
        )
