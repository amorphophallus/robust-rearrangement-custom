import json

import numpy as np
import pytest
import requests

from src.eval.vlm_guidance import (
    VLMGuidanceClient,
    VLMGuidanceError,
    policy_bundles_from_vlm,
    resolve_policy_depth_contract,
)


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload
        self.status_code = 200

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


class ErrorResponse(FakeResponse):
    def __init__(self, payload):
        super().__init__(payload)
        self.status_code = 422

    def raise_for_status(self):
        raise RuntimeError("422 Unprocessable Entity")


class FakeSession:
    def __init__(self):
        self.last_files = None
        self.posted_metadata = []

    def post(self, url, *, files, headers, timeout):
        self.last_files = files
        metadata = json.loads(files["metadata"][1])
        self.posted_metadata.append(metadata)
        rows = []
        for item in reversed(metadata["items"]):
            rows.append(
                {
                    "request_id": item["request_id"],
                    "skill": "place",
                    "skill_confidence": None,
                    "skill_probabilities": None,
                    "point_1000": [500.0, 500.0],
                    "point_px": [159.5, 119.5],
                    "generated_text": '{"skill":"place","target_point_2d":[159.5,119.5]}',
                }
            )
        return FakeResponse(
            {
                "model_revision": "revision",
                "policy_version": 3,
                "model_mode": "original_sft",
                "predictions": rows,
                "timing_ms": {"total": 12.0},
            }
        )

    def get(self, url, *, headers, timeout):
        return FakeResponse(
            {
                "status": "ready",
                "model_revision": "revision",
                "policy_version": 3,
                "model_mode": "original_sft",
                "device": "cuda:0",
            }
        )


class ErrorSession(FakeSession):
    def post(self, url, *, files, headers, timeout):
        return ErrorResponse(
            {
                "detail": "env0-step495: target_point_2d is outside the front image"
            }
        )


class OutOfFrameSession(FakeSession):
    def post(self, url, *, files, headers, timeout):
        metadata = json.loads(files["metadata"][1])
        request_id = metadata["items"][0]["request_id"]
        return FakeResponse(
            {
                "model_revision": "revision",
                "policy_version": 3,
                "model_mode": "original_sft",
                "predictions": [
                    {
                        "request_id": request_id,
                        "skill": "pick",
                        "skill_confidence": None,
                        "skill_probabilities": None,
                        "point_1000": [1225.7, 895.4],
                        "point_px": [391.0, 214.0],
                        "generated_text": (
                            '{"skill":"pick","target_point_2d":[391.0,214.0]}'
                        ),
                        "parse_error": (
                            "target_point_2d is outside the front image: [391.0, 214.0]"
                        ),
                    }
                ],
                "timing_ms": {"total": 12.0},
            }
        )


class InvalidSkillSession(FakeSession):
    def post(self, url, *, files, headers, timeout):
        metadata = json.loads(files["metadata"][1])
        rows = []
        for item in metadata["items"]:
            rows.append(
                {
                    "request_id": item["request_id"],
                    "skill": "invalid",
                    "point_1000": None,
                    "point_px": None,
                    "generated_text": '{"skill":"invalid","target_point_2d":null}',
                    "parse_error": "unsupported generated skill: 'invalid'",
                }
            )
        return FakeResponse(
            {
                "model_revision": "revision",
                "policy_version": 3,
                "model_mode": "original_sft",
                "predictions": rows,
                "timing_ms": {"total": 12.0},
            }
        )


class StructuredSession(FakeSession):
    def get(self, url, *, headers, timeout):
        response = super().get(url, headers=headers, timeout=timeout)
        response.payload["model_mode"] = "structured"
        return response


class BatchErrorThenSingletonSession(FakeSession):
    def post(self, url, *, files, headers, timeout):
        metadata = json.loads(files["metadata"][1])
        if len(metadata["items"]) > 1:
            self.last_files = files
            self.posted_metadata.append(metadata)
            return ErrorResponse({"detail": "invalid generated JSON"})
        return super().post(url, files=files, headers=headers, timeout=timeout)


class BatchErrorThenMalformedSingletonSession(FakeSession):
    malformed_text = (
        '{"skill": "pick", "target_point_2d": [233.0, 116.0], '
        '"target_point_3d": [0.580921, 0.124111, 0.43].0}'
    )

    def post(self, url, *, files, headers, timeout):
        metadata = json.loads(files["metadata"][1])
        if len(metadata["items"]) > 1:
            self.last_files = files
            self.posted_metadata.append(metadata)
            return ErrorResponse({"detail": "invalid generated JSON"})
        if metadata["items"][0]["request_id"].startswith("env2-"):
            self.last_files = files
            self.posted_metadata.append(metadata)
            request_id = metadata["items"][0]["request_id"]
            return ErrorResponse(
                {
                    "detail": (
                        f"{request_id}: invalid generated JSON: expected ','; "
                        f"generated_text={self.malformed_text!r}"
                    )
                }
            )
        return super().post(url, files=files, headers=headers, timeout=timeout)


class ConnectTimeoutThenSuccessSession(FakeSession):
    def __init__(self):
        super().__init__()
        self.attempts = 0

    def post(self, url, *, files, headers, timeout):
        self.attempts += 1
        if self.attempts == 1:
            raise requests.exceptions.ConnectTimeout("temporary proxy connect timeout")
        return super().post(url, files=files, headers=headers, timeout=timeout)


class ReadTimeoutSession(FakeSession):
    def __init__(self):
        super().__init__()
        self.attempts = 0

    def post(self, url, *, files, headers, timeout):
        self.attempts += 1
        raise requests.exceptions.ReadTimeout("slow accepted inference")


def test_client_batches_images_and_restores_request_order():
    session = FakeSession()
    client = VLMGuidanceClient("http://vlm", session=session)
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    predictions, timing = client.predict(
        task="one_leg",
        front_images=[image, image],
        wrist_images=[image, image],
        state_infos=[{"base": {}}, {"base": {}}],
        step_idx=8,
    )

    assert [prediction.request_id for prediction in predictions] == [
        "env0-step8",
        "env1-step8",
    ]
    assert all(prediction.query_step == 8 for prediction in predictions)
    assert timing["total"] == 12.0
    assert session.last_files["front_0"][2] == "image/png"


def test_client_validates_ready_policy_version():
    client = VLMGuidanceClient("http://vlm", session=FakeSession())
    readiness = client.check_ready()

    assert readiness["policy_version"] == 3
    assert client.ready_model_revision == "revision"
    assert client.ready_model_mode == "original_sft"


def test_client_requires_exact_model_revision_when_configured():
    matching = VLMGuidanceClient(
        "http://vlm",
        session=FakeSession(),
        expected_model_revision="revision",
    )
    assert matching.check_ready()["model_revision"] == "revision"

    mismatching = VLMGuidanceClient(
        "http://vlm",
        session=FakeSession(),
        expected_model_revision="old-registered-revision",
    )
    with pytest.raises(VLMGuidanceError, match="model revision mismatch"):
        mismatching.check_ready()


def test_client_rejects_policy_cropped_images_at_vlm_boundary():
    client = VLMGuidanceClient("http://vlm", session=FakeSession())
    cropped = np.zeros((224, 224, 3), dtype=np.uint8)

    with pytest.raises(VLMGuidanceError, match="legacy VLM image contract"):
        client.predict(
            task="one_leg",
            front_images=[cropped],
            wrist_images=[cropped],
            state_infos=[{"base": {}}],
            step_idx=0,
        )


def test_policy_depth_contract_is_independent_from_vlm_contract():
    assert (
        resolve_policy_depth_contract(
            observation_type="rgbd",
            vision_model="resnet18_rgbd",
            requested="legacy-signed",
        )
        == "legacy_signed"
    )
    assert (
        resolve_policy_depth_contract(
            observation_type="rgbd",
            vision_model="resnet18_rgbd",
            requested="positive-meters",
        )
        == "positive_meters"
    )
    assert (
        resolve_policy_depth_contract(
            observation_type="rgb",
            vision_model="resnet18",
            requested="positive-meters",
        )
        == "not_applicable"
    )


def test_original_sft_keeps_batched_request_after_readiness_check():
    session = FakeSession()
    client = VLMGuidanceClient("http://vlm", session=session)
    client.check_ready()
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    predictions, timing = client.predict(
        task="one_leg",
        front_images=[image, image, image],
        wrist_images=[image, image, image],
        state_infos=[{"base": {}}, {"base": {}}, {"base": {}}],
        step_idx=48,
    )

    assert [len(metadata["items"]) for metadata in session.posted_metadata] == [3]
    assert [prediction.request_id for prediction in predictions] == [
        "env0-step48",
        "env1-step48",
        "env2-step48",
    ]
    assert timing["total"] == 12.0


def test_original_sft_retries_batch_422_as_singletons():
    session = BatchErrorThenSingletonSession()
    client = VLMGuidanceClient("http://vlm", session=session)
    client.check_ready()
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    predictions, timing = client.predict(
        task="one_leg",
        front_images=[image, image, image],
        wrist_images=[image, image, image],
        state_infos=[{"base": {}}, {"base": {}}, {"base": {}}],
        step_idx=48,
    )

    assert [len(metadata["items"]) for metadata in session.posted_metadata] == [3, 1, 1, 1]
    assert [prediction.request_id for prediction in predictions] == [
        "env0-step48",
        "env1-step48",
        "env2-step48",
    ]
    assert timing["total"] == 36.0
    assert client.transport_stats() == {
        "model_mode": "original_sft",
        "prediction_http_request_count": 4,
        "batch_prediction_request_count": 1,
        "singleton_prediction_request_count": 3,
        "prediction_transport_retry_count": 0,
        "batch_422_retry_count": 1,
        "invalid_json_prefix_recovery_count": 0,
        "clamped_point_count": 0,
        "invalid_parse_error_counts": {},
    }


def test_original_sft_recovers_valid_control_prefix_from_malformed_3d_suffix():
    session = BatchErrorThenMalformedSingletonSession()
    client = VLMGuidanceClient("http://vlm", session=session)
    client.check_ready()
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    predictions, _ = client.predict(
        task="lamp",
        front_images=[image, image, image],
        wrist_images=[image, image, image],
        state_infos=[{"base": {}}, {"base": {}}, {"base": {}}],
        step_idx=760,
    )

    recovered = predictions[2]
    assert recovered.request_id == "env2-step760"
    assert recovered.skill == "pick"
    np.testing.assert_array_equal(recovered.point_px, [233.0, 116.0])
    assert recovered.recovered_from_invalid_json is True
    assert recovered.generated_text == session.malformed_text
    assert client.transport_stats()["invalid_json_prefix_recovery_count"] == 1


def test_original_sft_does_not_recover_invalid_control_prefix():
    session = BatchErrorThenMalformedSingletonSession()
    session.malformed_text = (
        '{"skill": "pick", "target_point_2d": [333.0, 116.0], '
        '"target_point_3d": [0.58, 0.12, 0.43].0}'
    )
    client = VLMGuidanceClient("http://vlm", session=session)
    client.check_ready()
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    try:
        client.predict(
            task="lamp",
            front_images=[image, image, image],
            wrist_images=[image, image, image],
            state_infos=[{"base": {}}, {"base": {}}, {"base": {}}],
            step_idx=760,
        )
    except Exception as error:
        message = str(error)
    else:
        raise AssertionError("expected malformed out-of-bounds point to fail closed")

    assert "invalid generated JSON" in message
    assert client.transport_stats()["invalid_json_prefix_recovery_count"] == 0


def test_client_retries_one_transient_transport_timeout():
    session = ConnectTimeoutThenSuccessSession()
    client = VLMGuidanceClient("http://vlm", session=session)
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    predictions, _ = client.predict(
        task="lamp",
        front_images=[image, image, image],
        wrist_images=[image, image, image],
        state_infos=[{"base": {}}, {"base": {}}, {"base": {}}],
        step_idx=200,
    )

    assert len(predictions) == 3
    assert session.attempts == 2
    stats = client.transport_stats()
    assert stats["prediction_http_request_count"] == 2
    assert stats["batch_prediction_request_count"] == 2
    assert stats["prediction_transport_retry_count"] == 1


def test_client_does_not_duplicate_an_ambiguous_read_timeout():
    session = ReadTimeoutSession()
    client = VLMGuidanceClient("http://vlm", session=session)
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    try:
        client.predict(
            task="lamp",
            front_images=[image, image, image],
            wrist_images=[image, image, image],
            state_infos=[{"base": {}}, {"base": {}}, {"base": {}}],
            step_idx=200,
        )
    except Exception as error:
        message = str(error)
    else:
        raise AssertionError("expected read timeout to fail without replay")

    assert "exceeded the read timeout" in message
    assert session.attempts == 1
    assert client.transport_stats()["prediction_transport_retry_count"] == 0


def test_structured_model_keeps_batched_request_after_readiness_check():
    session = StructuredSession()
    client = VLMGuidanceClient("http://vlm", session=session)
    client.check_ready()
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    client.predict(
        task="lamp",
        front_images=[image, image, image],
        wrist_images=[image, image, image],
        state_infos=[{"base": {}}, {"base": {}}, {"base": {}}],
        step_idx=8,
    )

    assert [len(metadata["items"]) for metadata in session.posted_metadata] == [3]


def test_client_preserves_server_error_detail():
    client = VLMGuidanceClient("http://vlm", session=ErrorSession())
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    try:
        client.predict(
            task="round_table",
            front_images=[image],
            wrist_images=[image],
            state_infos=[{"base": {}}],
            step_idx=495,
        )
    except Exception as error:
        message = str(error)
    else:
        raise AssertionError("expected prediction failure")

    assert "outside the front image" in message
    assert "env0-step495" in message


def test_relaxed_client_preserves_raw_point_and_clips_policy_marker(monkeypatch):
    session = OutOfFrameSession()
    client = VLMGuidanceClient(
        "http://vlm",
        session=session,
        allow_out_of_frame_points=True,
    )
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    predictions, _ = client.predict(
        task="one_leg",
        front_images=[image],
        wrist_images=[image],
        state_infos=[{"base": {}}],
        step_idx=8,
    )

    np.testing.assert_array_equal(predictions[0].point_px, [391.0, 214.0])
    monkeypatch.setenv("VLM_CLIP_OUT_OF_FRAME_POINTS", "1")
    bundle = policy_bundles_from_vlm(
        [{"skill": "pick", "guidance_point_2d": {"color_image2": np.array([10.0, 20.0])}}],
        predictions,
        step_idx=8,
    )[0]

    np.testing.assert_array_equal(bundle["guidance_point_2d"]["color_image2"], [319.0, 214.0])
    np.testing.assert_array_equal(bundle["vlm_annotation"]["point_px"], [391.0, 214.0])


def test_strict_client_rejects_server_out_of_frame_point():
    client = VLMGuidanceClient("http://vlm", session=OutOfFrameSession())
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    try:
        client.predict(
            task="one_leg",
            front_images=[image],
            wrist_images=[image],
            state_infos=[{"base": {}}],
            step_idx=8,
        )
    except Exception as error:
        message = str(error)
    else:
        raise AssertionError("expected strict client to reject out-of-frame point")

    assert "outside front image" in message


def test_relaxed_client_records_invalid_skill_without_substitution(monkeypatch):
    monkeypatch.setenv("VLM_ALLOW_INVALID_PREDICTIONS", "1")
    client = VLMGuidanceClient("http://vlm", session=InvalidSkillSession())
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    predictions, _ = client.predict(
        task="one_leg",
        front_images=[image],
        wrist_images=[image],
        state_infos=[{"base": {}}],
        step_idx=655,
    )

    prediction = predictions[0]
    assert prediction.skill is None
    assert prediction.point_px is None
    assert prediction.point_1000 is None
    assert prediction.model_output_valid is False
    assert prediction.parse_error == "unsupported generated skill: 'invalid'"
    assert prediction.generated_text == '{"skill":"invalid","target_point_2d":null}'


def test_strict_client_rejects_invalid_skill(monkeypatch):
    monkeypatch.delenv("VLM_ALLOW_INVALID_PREDICTIONS", raising=False)
    client = VLMGuidanceClient("http://vlm", session=InvalidSkillSession())
    image = np.zeros((240, 320, 3), dtype=np.uint8)

    try:
        client.predict(
            task="one_leg",
            front_images=[image],
            wrist_images=[image],
            state_infos=[{"base": {}}],
            step_idx=655,
        )
    except Exception as error:
        message = str(error)
    else:
        raise AssertionError("expected strict client to reject invalid skill")

    assert "invalid skill" in message


def test_policy_bundle_preserves_oracle_diagnostics_but_uses_vlm_outputs():
    session = FakeSession()
    client = VLMGuidanceClient("http://vlm", session=session)
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    predictions, _ = client.predict(
        task="one_leg",
        front_images=[image],
        wrist_images=[image],
        state_infos=[{"base": {}}],
        step_idx=0,
    )
    oracle = {
        "skill": "pick",
        "guidance_point_2d": {"color_image2": np.array([10.0, 20.0])},
        "guidance_pose": np.eye(4),
    }
    bundle = policy_bundles_from_vlm([oracle], predictions, step_idx=3)[0]

    assert bundle["skill"] == "place"
    np.testing.assert_array_equal(bundle["guidance_point_2d"]["color_image2"], [159.5, 119.5])
    assert bundle["oracle_skill"] == "pick"
    np.testing.assert_array_equal(
        bundle["oracle_guidance_point_2d"]["color_image2"], [10.0, 20.0]
    )
    assert bundle["vlm_annotation"]["cache_age_steps"] == 3
    assert bundle["vlm_annotation"]["skill_confidence"] is None
    assert "target_point_2d" in bundle["vlm_annotation"]["generated_text"]
    assert bundle["vlm_annotation"]["recovered_from_invalid_json"] is False
