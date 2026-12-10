"""Tests for model checkpoint validation, ambiguity/confidence separation, and Flask dashboard APIs."""
import io
import os
import sys
import cv2
import numpy as np
import pytest

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.config import load_config
from inference.utils import (
    compute_verdict_scores,
    inspect_configured_models,
    load_ensemble_models,
)
from web.app import create_app


def test_untrained_efficientnet_excluded_from_inference():
    """Verifies untrained EfficientNetB0 is skipped and only trained MobileNetV2 checkpoint loads."""
    config = load_config(os.path.join(PROJECT_ROOT, "config"))
    availability = inspect_configured_models(config, project_root=PROJECT_ROOT)

    assert availability["mobilenetv2"]["available"] is True
    assert availability["efficientnetb0"]["available"] is False
    assert availability["efficientnetb0"]["status"] == "not_configured"

    models = load_ensemble_models(config, project_root=PROJECT_ROOT)
    assert list(models.keys()) == ["mobilenetv2"]


def test_load_ensemble_raises_when_no_trained_checkpoints(tmp_path):
    """Verifies inference fails cleanly instead of fabricating predictions from untrained heads."""
    empty_cfg = {
        "inference": {
            "models": {
                "mobilenetv2_path": str(tmp_path / "missing_mobilenet.keras"),
                "efficientnetb0_path": None,
                "allow_untrained_fallback": False,
            }
        }
    }
    with pytest.raises(RuntimeError, match="No trained model checkpoints"):
        load_ensemble_models(empty_cfg, project_root=str(tmp_path))


def test_ambiguity_not_labeled_as_high_confidence():
    """Verifies marginal ~0.50 scores yield high ambiguity_score and low decisiveness confidence."""
    uncertain_scores = compute_verdict_scores("UNCERTAIN / NEEDS REVIEW", 0.50, face_count=5)
    assert uncertain_scores["prediction_probability"] == pytest.approx(0.50, abs=1e-6)
    assert uncertain_scores["ambiguity_score"] == pytest.approx(100.0, abs=1e-4)
    assert uncertain_scores["confidence"] == pytest.approx(0.0, abs=1e-4)
    assert uncertain_scores["score_label"] == "Ambiguity / Uncertainty"

    fake_scores = compute_verdict_scores("DEEPFAKE", 0.88, face_count=5)
    assert fake_scores["confidence"] == pytest.approx(88.0, abs=1e-4)
    assert fake_scores["score_label"] == "Manipulation Confidence"

    no_face_scores = compute_verdict_scores("UNCERTAIN / NEEDS REVIEW", 0.50, face_count=0)
    assert no_face_scores["prediction_probability"] is None
    assert no_face_scores["confidence"] == 0.0
    assert no_face_scores["ambiguity_score"] == 100.0


def test_web_endpoints_and_video_with_and_without_face(tmp_path):
    """Validates /api/health, /api/metrics, image sample, no-face video, and face video."""
    app = create_app(config_dir="config")
    client = app.test_client()

    # 1. Frontend page
    res_index = client.get("/")
    assert res_index.status_code == 200

    # 2. Health endpoint
    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    health = res_health.get_json()
    assert health["status"] == "ok"
    assert health["active_mode"] == "single_model_visual"
    assert health["available_trained_models"] == ["mobilenetv2"]
    assert health["model_availability"]["mobilenetv2"]["available"] is True
    assert health["model_availability"]["efficientnetb0"]["available"] is False
    assert health["capabilities"]["audio_analysis"] is False
    assert health["capabilities"]["cross_modal_attention"] is False

    # 3. Metrics endpoint
    res_metrics = client.get("/api/metrics")
    assert res_metrics.status_code == 200
    assert "model_availability" in res_metrics.get_json()

    # 4. Image sample inference
    res_img = client.post("/api/sample/image")
    assert res_img.status_code == 200
    img_data = res_img.get_json()
    assert list(img_data["model_probabilities"].keys()) == ["mobilenetv2"]
    assert "efficientnetb0" not in img_data["model_probabilities"]
    assert img_data["face_detected"] is True
    assert img_data["verdict"] == "UNCERTAIN / NEEDS REVIEW"
    assert img_data["ambiguity_score"] > 90.0
    assert img_data["confidence"] < 10.0

    report_img = img_data["forensic_report"]
    for key in (
        "input_filename",
        "analysis_timestamp",
        "model_availability",
        "sampled_frames",
        "detected_faces",
        "per_frame_predictions",
        "aggregated_visual_score",
        "final_verdict",
        "explanation",
        "limitations",
        "disclaimer",
    ):
        assert key in report_img

    # 5. Built-in sample video inference (now detects faces reliably across sampled frames)
    res_vid_sample = client.post("/api/sample/video")
    assert res_vid_sample.status_code == 200
    vid_sample = res_vid_sample.get_json()
    assert vid_sample["video_metadata"]["sampled_frames"] == 3
    assert vid_sample["video_metadata"]["analyzed_faces"] == 3
    assert list(vid_sample["model_probabilities"].keys()) == ["mobilenetv2"]
    assert vid_sample["aggregated_visual_score"] is not None
    assert "per_frame_predictions" in vid_sample["forensic_report"]

    # 6. Uploaded video with NO detectable faces (blank frames)
    nofaces_video_path = tmp_path / "no_face_video.mp4"
    nf_writer = cv2.VideoWriter(str(nofaces_video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (120, 120))
    for _ in range(25):
        nf_writer.write(np.zeros((120, 120, 3), dtype=np.uint8))
    nf_writer.release()

    with open(nofaces_video_path, "rb") as nf_file:
        res_vid_nofaces = client.post(
            "/api/predict",
            data={"file": (io.BytesIO(nf_file.read()), "no_face_video.mp4")},
            content_type="multipart/form-data",
        )
    assert res_vid_nofaces.status_code == 200
    vid_nf = res_vid_nofaces.get_json()
    assert vid_nf["video_metadata"]["sampled_frames"] > 0
    assert vid_nf["video_metadata"]["analyzed_faces"] == 0
    assert vid_nf["verdict"] == "UNCERTAIN / NEEDS REVIEW"
    assert "No human faces detected" in vid_nf["reason"]

    # 7. Uploaded video WITH visible face (generated from sample_face.jpg)
    face_img_path = os.path.join(PROJECT_ROOT, "outputs", "sample_tests", "sample_face.jpg")
    face_frame = cv2.imread(face_img_path)
    assert face_frame is not None
    h, w = face_frame.shape[:2]
    face_video_path = tmp_path / "face_test_video.mp4"
    writer = cv2.VideoWriter(str(face_video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for _ in range(35):  # With frame_skip=10 -> 4 sampled frames (>= min_analyzed_faces=3)
        writer.write(face_frame)
    writer.release()

    with open(face_video_path, "rb") as vf:
        res_vid_face = client.post(
            "/api/predict",
            data={"file": (io.BytesIO(vf.read()), "face_test_video.mp4")},
            content_type="multipart/form-data",
        )
    assert res_vid_face.status_code == 200
    vid_face = res_vid_face.get_json()
    assert vid_face["video_metadata"]["sampled_frames"] == 4
    assert vid_face["video_metadata"]["analyzed_faces"] >= 3
    assert len(vid_face["frame_predictions"]) == 4
    assert list(vid_face["model_probabilities"].keys()) == ["mobilenetv2"]
    assert vid_face["aggregated_visual_score"] is not None
    assert "per_frame_predictions" in vid_face["forensic_report"]
    assert vid_face["forensic_report"]["detected_faces"] >= 3

    # Clear test scan entries so history stays clean
    res_clear = client.post("/api/history/clear")
    assert res_clear.status_code == 200
