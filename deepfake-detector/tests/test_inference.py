"""Unit and integration tests for Phase 5 & Phase 6 inference and forensic uncertainty decision layer."""
import os
import sys
from unittest.mock import MagicMock, patch
import pytest
import numpy as np
import cv2

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common.exceptions import FrameExtractionError
from inference.utils import (
    fuse_probabilities,
    aggregate_frame_predictions,
    evaluate_forensic_uncertainty,
    HONEST_SCOPE_DISCLAIMER,
)
from inference.predict_image import predict_single_image, InferenceResult
from inference.predict_video import predict_video_deepfake


@pytest.fixture
def base_config():
    """Provides standard test configuration for inference."""
    return {
        "inference": {
            "models": {
                "mobilenetv2_path": None,
                "efficientnetb0_path": None,
            },
            "fusion": {
                "method": "weighted_average",
                "weights": {
                    "mobilenetv2": 0.5,
                    "efficientnetb0": 0.5,
                },
            },
            "video": {
                "frame_skip": 2,
                "min_face_size": 10,
                "crop_padding": 0.15,
                "target_width": 224,
                "target_height": 224,
                "batch_size": 4,
            },
            "aggregation": {
                "method": "top_k_suspicious",
                "top_k_ratio": 0.5,
            },
            "uncertainty": {
                "real_threshold": 0.35,
                "fake_threshold": 0.65,
                "disagreement_threshold": 0.30,
                "min_analyzed_faces": 3,
            },
        }
    }


# =====================================================================
# 1. Model Fusion Tests
# =====================================================================
def test_model_fusion():
    """Tests probability fusion algorithms with equal weights, custom weights, and max."""
    # Empty
    assert fuse_probabilities({}) == 0.5

    # Single model
    assert fuse_probabilities({"mobilenetv2": 0.82}) == 0.82

    # Equal weights average
    probs = {"mobilenetv2": 0.80, "efficientnetb0": 0.60}
    fused_avg = fuse_probabilities(probs, method="average")
    assert pytest.approx(fused_avg, 0.001) == 0.70

    # Weighted average (70% MobileNet, 30% EfficientNet)
    weights = {"mobilenetv2": 0.7, "efficientnetb0": 0.3}
    fused_weighted = fuse_probabilities(probs, weights=weights, method="weighted_average")
    expected = 0.80 * 0.7 + 0.60 * 0.3
    assert pytest.approx(fused_weighted, 0.001) == expected

    # Max strategy
    fused_max = fuse_probabilities(probs, method="max")
    assert pytest.approx(fused_max, 0.001) == 0.80


# =====================================================================
# 2. Frame Aggregation Tests
# =====================================================================
def test_frame_aggregation(base_config):
    """Tests frame-level aggregation using mean, max, and top-k suspicious."""
    # 0 faces
    empty_records = [
        {"face_detected": False, "fused_probability": None},
        {"face_detected": False, "fused_probability": None},
    ]
    res_empty = aggregate_frame_predictions(empty_records, base_config)
    assert res_empty["analyzed_faces"] == 0
    assert res_empty["aggregated_probability"] == 0.0

    # 4 face frames: probabilities [0.10, 0.20, 0.80, 0.90]
    records = [
        {"face_detected": True, "fused_probability": 0.10},
        {"face_detected": True, "fused_probability": 0.20},
        {"face_detected": False, "fused_probability": None},
        {"face_detected": True, "fused_probability": 0.80},
        {"face_detected": True, "fused_probability": 0.90},
    ]
    
    # top_k_ratio = 0.5 -> Top 2 frames (0.90, 0.80) averaged = 0.85
    res_topk = aggregate_frame_predictions(records, base_config)
    assert res_topk["analyzed_faces"] == 4
    assert res_topk["top_k_count"] == 2
    assert pytest.approx(res_topk["aggregated_probability"], 0.001) == 0.85
    assert pytest.approx(res_topk["mean_fused_probability"], 0.001) == 0.50
    assert pytest.approx(res_topk["max_fused_probability"], 0.001) == 0.90

    # Test with method='mean'
    mean_cfg = dict(base_config)
    mean_cfg["inference"]["aggregation"]["method"] = "mean"
    res_mean = aggregate_frame_predictions(records, mean_cfg)
    assert pytest.approx(res_mean["aggregated_probability"], 0.001) == 0.50

    # Test with method='max'
    max_cfg = dict(base_config)
    max_cfg["inference"]["aggregation"]["method"] = "max"
    res_max = aggregate_frame_predictions(records, max_cfg)
    assert pytest.approx(res_max["aggregated_probability"], 0.001) == 0.90


# =====================================================================
# 3. Uncertainty-Aware Forensic Decision Layer Tests
# =====================================================================
def test_uncertain_cases(base_config):
    """Verifies that marginal probabilities, model disagreements, and low face counts trigger UNCERTAIN."""
    # Case A: Clear REAL
    v_real, r_real, _ = evaluate_forensic_uncertainty(
        fused_prob=0.15,
        model_probs={"mobilenetv2": 0.14, "efficientnetb0": 0.16},
        face_count=5,
        config=base_config
    )
    assert v_real == "REAL"
    assert "consistent with authentic media" in r_real

    # Case B: Clear DEEPFAKE
    v_fake, r_fake, _ = evaluate_forensic_uncertainty(
        fused_prob=0.88,
        model_probs={"mobilenetv2": 0.86, "efficientnetb0": 0.90},
        face_count=5,
        config=base_config
    )
    assert v_fake == "DEEPFAKE"
    assert "visual anomalies indicative" in r_fake

    # Case C: Ambiguous Probability Band (fused=0.50 between 0.35 and 0.65)
    v_ambig, r_ambig, _ = evaluate_forensic_uncertainty(
        fused_prob=0.50,
        model_probs={"mobilenetv2": 0.49, "efficientnetb0": 0.51},
        face_count=5,
        config=base_config
    )
    assert v_ambig == "UNCERTAIN / NEEDS REVIEW"
    assert "Marginal score" in r_ambig

    # Case D: High Model Disagreement (|0.90 - 0.20| = 0.70 > 0.30)
    v_disagree, r_disagree, metrics = evaluate_forensic_uncertainty(
        fused_prob=0.55,
        model_probs={"mobilenetv2": 0.90, "efficientnetb0": 0.20},
        face_count=5,
        config=base_config
    )
    assert v_disagree == "UNCERTAIN / NEEDS REVIEW"
    assert "High model conflict" in r_disagree
    assert metrics["model_disagreement"] == 0.70

    # Case E: Insufficient Face Density (face_count = 2 < min_analyzed_faces = 3)
    v_sparse, r_sparse, _ = evaluate_forensic_uncertainty(
        fused_prob=0.95,
        model_probs={"mobilenetv2": 0.95, "efficientnetb0": 0.95},
        face_count=2,
        config=base_config
    )
    assert v_sparse == "UNCERTAIN / NEEDS REVIEW"
    assert "Insufficient facial evidence" in r_sparse


# =====================================================================
# 4. Invalid Video Handling Tests
# =====================================================================
def test_invalid_videos(tmp_path, base_config):
    """Verifies that non-existent or corrupt video files raise FrameExtractionError."""
    # Non-existent video
    with pytest.raises(FrameExtractionError):
        predict_video_deepfake("non_existent_video_path_xyz.mp4", config=base_config)

    # Empty zero-byte file
    corrupt_file = tmp_path / "corrupt_video.mp4"
    corrupt_file.write_bytes(b"")
    with pytest.raises(FrameExtractionError):
        predict_video_deepfake(str(corrupt_file), config=base_config)


# =====================================================================
# 5. No-Face Frame Handling Tests
# =====================================================================
def test_no_face_frames(tmp_path, base_config):
    """Verifies handling when no faces are detected in images or video frames."""
    mock_model = MagicMock()
    mock_model.predict.return_value = np.array([[0.10]])

    # 1. Blank image (pure black image has no face)
    blank_img = np.zeros((300, 300, 3), dtype=np.uint8)
    res_img = predict_single_image(blank_img, model=mock_model, config=base_config)
    assert res_img["face_detected"] is False
    assert res_img["verdict"] == "UNCERTAIN / NEEDS REVIEW"
    assert "No human faces detected" in res_img["reason"]

    # 2. Blank video (all frames blank, no faces)
    video_path = str(tmp_path / "no_face_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, 10.0, (100, 100))
    for _ in range(6):
        out.write(np.zeros((100, 100, 3), dtype=np.uint8))
    out.release()

    res_vid = predict_video_deepfake(video_path, model=mock_model, config=base_config)
    assert res_vid["video_metadata"]["analyzed_faces"] == 0
    assert res_vid["verdict"] == "UNCERTAIN / NEEDS REVIEW"
    assert "No human faces detected" in res_vid["reason"]


# =====================================================================
# 6. Image Inference Tests
# =====================================================================
def test_image_inference(base_config):
    """Tests full single-image inference flow, schema, and tuple unpacking."""
    mock_m = MagicMock()
    mock_m.predict.return_value = np.array([[0.88]])
    mock_e = MagicMock()
    mock_e.predict.return_value = np.array([[0.84]])
    models = {"mobilenetv2": mock_m, "efficientnetb0": mock_e}

    synthetic_img = np.ones((250, 250, 3), dtype=np.uint8) * 128

    with patch("inference.predict_image.FaceDetector") as mock_detector_cls:
        instance = mock_detector_cls.return_value
        instance.__enter__.return_value = instance
        instance.detect_largest_face.return_value = (50, 50, 100, 100)

        result = predict_single_image(synthetic_img, model=models, config=base_config)

        # Dictionary schema validation
        assert result["input_type"] == "image"
        assert result["face_detected"] is True
        assert result["bounding_box"] == (50, 50, 100, 100)
        assert "mobilenetv2" in result["model_probabilities"]
        assert "efficientnetb0" in result["model_probabilities"]
        assert pytest.approx(result["fused_probability"], 0.001) == 0.86
        assert result["verdict"] == "DEEPFAKE"
        assert result["confidence"] > 80.0
        assert HONEST_SCOPE_DISCLAIMER in result["disclaimer"]

        # Tuple unpacking compatibility test
        verdict, fused_prob = result
        assert verdict == "DEEPFAKE"
        assert pytest.approx(fused_prob, 0.001) == 0.86


# =====================================================================
# 7. Video Inference Tests (Preserving required frame metadata)
# =====================================================================
def test_video_inference(tmp_path, base_config):
    """Tests end-to-end video inference and preservation of required frame metadata."""
    video_path = str(tmp_path / "test_sample.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(video_path, fourcc, 10.0, (200, 200))
    for _ in range(10):
        frame = np.ones((200, 200, 3), dtype=np.uint8) * 200
        out.write(frame)
    out.release()

    mock_m = MagicMock()
    mock_m.predict.side_effect = lambda batch, **kwargs: np.full((len(batch), 1), 0.12)
    mock_e = MagicMock()
    mock_e.predict.side_effect = lambda batch, **kwargs: np.full((len(batch), 1), 0.16)
    models = {"mobilenetv2": mock_m, "efficientnetb0": mock_e}

    with patch("inference.predict_video.FaceDetector") as mock_detector_cls:
        instance = mock_detector_cls.return_value
        instance.__enter__.return_value = instance
        instance.detect_largest_face.return_value = (40, 40, 80, 80)

        result = predict_video_deepfake(video_path, model=models, config=base_config)

        # Video metadata validation
        meta = result["video_metadata"]
        assert meta["total_frames"] == 10
        assert meta["sampled_frames"] == 5  # frame_skip=2
        assert meta["analyzed_faces"] == 5

        # Frame record preservation requirements:
        # frame_number, timestamp, per-model prob, fused prob, final classification
        frame_preds = result["frame_predictions"]
        assert len(frame_preds) == 5
        for rec in frame_preds:
            assert "frame_number" in rec
            assert "timestamp_seconds" in rec
            assert "timestamp_str" in rec
            assert "mobilenetv2" in rec["model_probabilities"]
            assert "efficientnetb0" in rec["model_probabilities"]
            assert "fused_probability" in rec
            assert "frame_classification" in rec
            assert rec["frame_classification"] == "REAL"

        # Final video verdict validation
        assert result["verdict"] == "REAL"
        assert result["confidence"] > 80.0
        assert pytest.approx(result["fused_probability"], 0.01) == 0.14
        assert HONEST_SCOPE_DISCLAIMER in result["disclaimer"]

