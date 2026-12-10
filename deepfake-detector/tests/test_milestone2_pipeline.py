"""Comprehensive Milestone 2 pipeline tests covering audio models, manifests, training, inference, and Flask APIs."""
import csv
import json
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
import pytest
import soundfile as sf
import tensorflow as tf

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common.audio_utils import get_ffmpeg_executable
from common.config import load_config
from preprocessing.manifest import MANIFEST_COLUMNS
from preprocessing.spectrogram import AudioSpectrogramPreprocessor, save_spectrogram


def _find_file(root_dir: str, filename: str) -> Optional[str]:
    """Recursively locates the first matching filename under root_dir."""
    for dirpath, _, filenames in os.walk(root_dir):
        if filename in filenames:
            return os.path.join(dirpath, filename)
    return None


def _write_synthetic_wav(path: str, duration_sec: float = 3.2, sample_rate: int = 16000) -> str:
    """Writes a deterministic multi-tone mono WAV file."""
    num_samples = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(123)
    waveform = (
        0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.04 * rng.normal(0.0, 1.0, size=num_samples)
    ).astype(np.float32)
    sf.write(path, waveform, sample_rate)
    return path


def _write_face_video(path: str, fps: float = 10.0, num_frames: int = 35, with_audio: bool = True) -> str:
    """Writes a synthetic face video (from sample_face.jpg) with optional FFmpeg-muxed audio."""
    face_img_path = os.path.join(PROJECT_ROOT, "outputs", "sample_tests", "sample_face.jpg")
    face_frame = cv2.imread(face_img_path)
    if face_frame is None:
        face_frame = np.full((160, 160, 3), 128, dtype=np.uint8)

    h, w = face_frame.shape[:2]
    silent_path = path if not with_audio else f"{path}.silent.mp4"
    writer = cv2.VideoWriter(silent_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    assert writer.isOpened(), f"Failed to initialize VideoWriter for {silent_path}"
    try:
        for _ in range(num_frames):
            writer.write(face_frame)
    finally:
        writer.release()

    if not with_audio:
        return silent_path

    wav_path = f"{path}.audio.wav"
    _write_synthetic_wav(wav_path, duration_sec=max(1.5, num_frames / fps), sample_rate=16000)
    ffmpeg_exe = get_ffmpeg_executable()
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            silent_path,
            "-i",
            wav_path,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"FFmpeg muxing failed: {proc.stderr}"
    for tmp_file in (silent_path, wav_path):
        if os.path.exists(tmp_file):
            os.remove(tmp_file)
    return path


def _write_csv(path: str, fieldnames: List[str], rows: List[Dict[str, Any]]) -> str:
    """Writes rows to a CSV file with explicit column order."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _build_synthetic_multimodal_fixtures(base_dir: str, include_missing_audio_row: bool = True) -> Dict[str, Any]:
    """Creates disjoint train/val/test z-score .npy spectrograms, face crop .jpgs, manifest CSV, and alignment CSV."""
    rng = np.random.default_rng(77)
    specs_dir = os.path.join(base_dir, "specs")
    crops_dir = os.path.join(base_dir, "crops")
    os.makedirs(specs_dir, exist_ok=True)
    os.makedirs(crops_dir, exist_ok=True)

    manifest_rows: List[Dict[str, Any]] = []
    alignment_rows: List[Dict[str, Any]] = []
    alignment_cols = [
        "sample_id",
        "segment_idx",
        "dataset_source",
        "subject_id",
        "source_clip_id",
        "split",
        "start_sec",
        "end_sec",
        "frame_start",
        "frame_end",
        "has_video",
        "has_audio",
        "visual_label",
        "audio_label",
        "multimodal_label",
        "spectrogram_path",
        "visual_crop_paths",
        "num_visual_crops",
    ]

    split_specs = [
        ("train", 0),
        ("train", 1),
        ("train", 0),
        ("train", 1),
        ("val", 0),
        ("val", 1),
        ("test", 0),
        ("test", 1),
    ]

    for idx, (split, label) in enumerate(split_specs):
        sample_id = f"sample_{split}_{idx}"
        subject_id = f"subj_{idx}"
        clip_id = f"clip_{idx}"

        # Dedicated z-score tensor with negative and positive values outside [0, 1].
        z_tensor = rng.normal(loc=0.0, scale=1.0, size=(224, 224, 3)).astype(np.float32)
        if label == 1:
            z_tensor[:64, :64, :] += 1.5
        for ch in range(3):
            c = z_tensor[:, :, ch]
            z_tensor[:, :, ch] = (c - np.mean(c)) / (np.std(c) + 1e-6)

        spec_path = save_spectrogram(z_tensor, os.path.join(specs_dir, f"{sample_id}.npy"))

        crop_path = os.path.join(crops_dir, f"{sample_id}.jpg")
        img_val = 200 if label == 1 else 60
        crop_img = np.full((224, 224, 3), img_val, dtype=np.uint8)
        assert cv2.imwrite(crop_path, crop_img)

        manifest_rows.append(
            {
                "sample_id": sample_id,
                "dataset_source": "fakeavceleb",
                "subject_id": subject_id,
                "source_clip_id": clip_id,
                "video_path": crop_path,
                "audio_path": spec_path,
                "has_video": True,
                "has_audio": True,
                "visual_label": label,
                "audio_label": label,
                "multimodal_label": label,
                "manipulation_method": "synthetic" if label == 1 else "real",
                "split": split,
            }
        )
        alignment_rows.append(
            {
                "sample_id": sample_id,
                "segment_idx": 0,
                "dataset_source": "fakeavceleb",
                "subject_id": subject_id,
                "source_clip_id": clip_id,
                "split": split,
                "start_sec": 0.0,
                "end_sec": 3.0,
                "frame_start": 0,
                "frame_end": 30,
                "has_video": True,
                "has_audio": True,
                "visual_label": label,
                "audio_label": label,
                "multimodal_label": label,
                "spectrogram_path": spec_path,
                "visual_crop_paths": crop_path,
                "num_visual_crops": 1,
            }
        )

    if include_missing_audio_row:
        silent_crop = os.path.join(crops_dir, "sample_silent.jpg")
        assert cv2.imwrite(silent_crop, np.full((224, 224, 3), 100, dtype=np.uint8))
        manifest_rows.append(
            {
                "sample_id": "sample_silent_train",
                "dataset_source": "faceforensics",
                "subject_id": "subj_silent",
                "source_clip_id": "clip_silent",
                "video_path": silent_crop,
                "audio_path": "",
                "has_video": True,
                "has_audio": False,
                "visual_label": 0,
                "audio_label": "",
                "multimodal_label": "",
                "manipulation_method": "real",
                "split": "train",
            }
        )
        alignment_rows.append(
            {
                "sample_id": "sample_silent_train",
                "segment_idx": 0,
                "dataset_source": "faceforensics",
                "subject_id": "subj_silent",
                "source_clip_id": "clip_silent",
                "split": "train",
                "start_sec": 0.0,
                "end_sec": 3.0,
                "frame_start": 0,
                "frame_end": 30,
                "has_video": True,
                "has_audio": False,
                "visual_label": 0,
                "audio_label": "",
                "multimodal_label": "",
                "spectrogram_path": "",
                "visual_crop_paths": silent_crop,
                "num_visual_crops": 1,
            }
        )

    manifest_csv = _write_csv(os.path.join(base_dir, "manifest.csv"), MANIFEST_COLUMNS, manifest_rows)
    alignment_csv = _write_csv(os.path.join(base_dir, "alignment.csv"), alignment_cols, alignment_rows)
    return {
        "manifest_csv": manifest_csv,
        "alignment_csv": alignment_csv,
        "expected_audio_count": len(split_specs),
        "expected_visual_count": len(split_specs) + (1 if include_missing_audio_row else 0),
    }


def _poll_job(client: Any, job_id: str, timeout_sec: float = 30.0) -> Dict[str, Any]:
    """Polls GET /api/jobs/<job_id> until completion and returns the job payload."""
    deadline = time.monotonic() + timeout_sec
    last_payload: Dict[str, Any] = {}
    while time.monotonic() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        last_payload = resp.get_json() or {}
        status = str(last_payload.get("status", "")).lower()
        if status in {"completed", "done", "succeeded"}:
            return last_payload
        if status in {"failed", "error"}:
            pytest.fail(f"Background job {job_id} failed: {last_payload}")
        time.sleep(0.15)
    pytest.fail(f"Timed out waiting for job {job_id}; last payload: {last_payload}")


def _extract_branch_info(status_payload: Dict[str, Any], branch_key: str, model_key: str) -> Dict[str, Any]:
    """Extracts per-model status dict from either nested or flat ModelRegistry status schemas."""
    branch = status_payload.get(branch_key)
    if isinstance(branch, dict):
        if model_key in branch and isinstance(branch[model_key], dict):
            return branch[model_key]
        return branch
    if isinstance(status_payload.get(model_key), dict):
        return status_payload[model_key]
    return {}


# ---------------------------------------------------------------------------
# 1. AudioEfficientNetBuilder
# ---------------------------------------------------------------------------


def test_audio_efficientnet_builder_and_keras_roundtrip(tmp_path):
    """Builds (224,224,3) float32 EfficientNetB0_Audio model and verifies .keras save/load roundtrip."""
    from training.models.audio_efficientnet import AudioEfficientNetBuilder

    config = {
        "audio": {"target_height": 224, "target_width": 224, "channels": 3},
        "model": {"weights": None, "fine_tune_layers": 0},
        "training": {
            "weights": None,
            "learning_rate": 1e-4,
            "batch_size": 2,
            "head": {"dropout_rate": 0.2},
        },
        "random_seed": 42,
    }
    builder = AudioEfficientNetBuilder(config)
    model = builder.build()

    assert model.name == "EfficientNetB0_Audio"
    assert tuple(model.input_shape) == (None, 224, 224, 3)
    assert tf.dtypes.as_dtype(model.inputs[0].dtype) == tf.float32
    assert tuple(model.output_shape) == (None, 1)

    layer_names = [layer.name for layer in model.layers]
    assert "audio_spectrogram_bn" in layer_names
    assert "audio_to_backbone_scale" in layer_names

    rng = np.random.default_rng(11)
    sample_batch = rng.normal(0.0, 1.0, size=(2, 224, 224, 3)).astype(np.float32)
    orig_preds = model.predict(sample_batch, verbose=0)
    assert orig_preds.shape == (2, 1)
    assert np.all((orig_preds >= 0.0) & (orig_preds <= 1.0))

    saved_path = str(tmp_path / "audio_effnet.keras")
    model.save(saved_path)
    assert os.path.isfile(saved_path)

    reloaded = tf.keras.models.load_model(saved_path)
    assert reloaded.name == "EfficientNetB0_Audio"
    reloaded_preds = reloaded.predict(sample_batch, verbose=0)
    assert np.allclose(orig_preds, reloaded_preds, atol=1e-5)


# ---------------------------------------------------------------------------
# 2. training.manifest_dataset
# ---------------------------------------------------------------------------


def test_manifest_dataset_identity_integrity_and_class_weights():
    """Verifies split identity integrity detection and balanced class weight calculation."""
    from training.manifest_dataset import (
        compute_balanced_class_weights,
        verify_split_identity_integrity,
    )

    disjoint_records = [
        {"sample_id": "s1", "subject_id": "sub_a", "source_clip_id": "clip_1", "split": "train", "audio_label": 0},
        {"sample_id": "s2", "subject_id": "sub_b", "source_clip_id": "clip_2", "split": "train", "audio_label": 1},
        {"sample_id": "s3", "subject_id": "sub_c", "source_clip_id": "clip_3", "split": "val", "audio_label": 0},
        {"sample_id": "s4", "subject_id": "sub_d", "source_clip_id": "clip_4", "split": "test", "audio_label": 1},
    ]
    clean_report = verify_split_identity_integrity(disjoint_records)
    assert clean_report["identity_independent_valid"] is True
    assert clean_report["overlapping_subjects"] == []
    assert clean_report["overlapping_clips"] == []
    assert clean_report["total_samples"] == 4

    subject_leak_records = disjoint_records + [
        {"sample_id": "s5", "subject_id": "sub_a", "source_clip_id": "clip_5", "split": "test", "audio_label": 1},
    ]
    subj_leak_report = verify_split_identity_integrity(subject_leak_records)
    assert subj_leak_report["identity_independent_valid"] is False
    assert "sub_a" in subj_leak_report["overlapping_subjects"]

    clip_leak_records = disjoint_records + [
        {"sample_id": "s6", "subject_id": "sub_z", "source_clip_id": "clip_2", "split": "val", "audio_label": 1},
    ]
    clip_leak_report = verify_split_identity_integrity(clip_leak_records)
    assert clip_leak_report["identity_independent_valid"] is False
    assert "clip_2" in clip_leak_report["overlapping_clips"]

    weights = compute_balanced_class_weights([0, 0, 0, 0, 1])
    assert set(weights.keys()) == {0, 1}
    assert weights[1] > weights[0] > 0.0
    assert weights[0] == pytest.approx(5.0 / (2.0 * 4.0), rel=1e-5)
    assert weights[1] == pytest.approx(5.0 / (2.0 * 1.0), rel=1e-5)


def test_manifest_dataset_audio_and_visual_loaders(tmp_path):
    """Verifies dedicated z-score audio loading, silent-row filtering, and [0, 1] visual crop loading."""
    from training.manifest_dataset import (
        load_audio_manifest_datasets,
        load_visual_manifest_datasets,
    )

    fixtures = _build_synthetic_multimodal_fixtures(str(tmp_path), include_missing_audio_row=True)
    cfg = {
        "audio": {"target_height": 224, "target_width": 224, "channels": 3, "normalization": "per_channel_zscore"},
        "training": {"img_height": 224, "img_width": 224, "img_channels": 3, "batch_size": 2},
        "random_seed": 42,
    }

    audio_train, audio_val, audio_test, audio_meta = load_audio_manifest_datasets(
        manifest_csv=fixtures["manifest_csv"],
        alignment_csv=fixtures["alignment_csv"],
        config=cfg,
    )
    assert audio_meta["identity_independent_valid"] is True
    assert "class_weights" in audio_meta

    audio_count = 0
    saw_zscore_range = False
    for ds in (audio_train, audio_val, audio_test):
        for batch_x, batch_y in ds:
            assert batch_x.dtype == tf.float32
            assert tuple(batch_x.shape[1:]) == (224, 224, 3)
            arr = batch_x.numpy()
            # Must NOT apply RGB /255.0 scaling to z-score tensors.
            if float(np.min(arr)) < -0.5 and float(np.max(arr)) > 1.2:
                saw_zscore_range = True
            audio_count += int(batch_x.shape[0])
            assert set(np.unique(batch_y.numpy().astype(int))).issubset({0, 1})

    assert audio_count == fixtures["expected_audio_count"]
    assert saw_zscore_range is True

    vis_train, vis_val, vis_test, vis_meta = load_visual_manifest_datasets(
        manifest_csv=fixtures["manifest_csv"],
        alignment_csv=fixtures["alignment_csv"],
        config=cfg,
    )
    assert vis_meta["identity_independent_valid"] is True
    if "normalization_mode" in vis_meta:
        assert vis_meta["normalization_mode"] == "zero_one"

    visual_count = 0
    for ds in (vis_train, vis_val, vis_test):
        for batch_x, _ in ds:
            assert batch_x.dtype == tf.float32
            assert tuple(batch_x.shape[1:]) == (224, 224, 3)
            arr = batch_x.numpy()
            assert float(np.min(arr)) >= 0.0 - 1e-5
            assert float(np.max(arr)) <= 1.0 + 1e-5
            visual_count += int(batch_x.shape[0])

    assert visual_count == fixtures["expected_visual_count"]


# ---------------------------------------------------------------------------
# 3. training.audio_trainer + training.branch_evaluator
# ---------------------------------------------------------------------------


def test_audio_trainer_and_branch_evaluator_e2e(tmp_path):
    """Runs synthetic E2E audio training + branch evaluation and verifies artifacts and metrics."""
    from training.audio_trainer import train_audio_model
    from training.branch_evaluator import evaluate_branch_checkpoint
    from training.manifest_dataset import load_audio_manifest_datasets

    fixtures = _build_synthetic_multimodal_fixtures(str(tmp_path / "data"), include_missing_audio_row=True)
    output_dir = str(tmp_path / "audio_exp")
    cfg = {
        "audio": {"target_height": 224, "target_width": 224, "channels": 3},
        "model": {"weights": None, "fine_tune_layers": 0},
        "training": {
            "weights": None,
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 1e-3,
            "resume": False,
            "head": {"dropout_rate": 0.1},
            "early_stopping": {"enabled": False},
            "reduce_lr": {"enabled": False},
            "tensorboard": {"enabled": False},
            "evaluation": {"threshold": 0.5, "batch_size": 2},
        },
        "paths": {"outputs_root": output_dir},
        "random_seed": 42,
    }

    result = train_audio_model(
        config=cfg,
        manifest_csv=fixtures["manifest_csv"],
        alignment_csv=fixtures["alignment_csv"],
        output_dir=output_dir,
        dataset_name="synthetic_asvspoof",
        dataset_version="0.1",
    )
    assert isinstance(result, dict)

    best_model_path = _find_file(output_dir, "best_model.keras")
    assert best_model_path is not None and os.path.isfile(best_model_path)

    metrics_json_path = _find_file(output_dir, "metrics.json")
    assert metrics_json_path is not None and os.path.isfile(metrics_json_path)
    with open(metrics_json_path, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)

    for required_key in ("accuracy", "precision", "recall", "f1_score", "specificity"):
        assert required_key in metrics_data
    assert any(k in metrics_data for k in ("roc_auc", "auc"))
    assert any(k in metrics_data for k in ("avg_latency_ms", "latency_ms"))

    exp_meta_path = _find_file(output_dir, "experiment_metadata.json")
    if exp_meta_path is not None:
        with open(exp_meta_path, "r", encoding="utf-8") as f:
            exp_meta = json.load(f)
        assert exp_meta.get("identity_independent_valid") is True
    else:
        assert metrics_data.get("identity_independent_valid") is True

    for plot_name in ("confusion_matrix.png", "roc_curve.png", "precision_recall_curve.png"):
        plot_path = _find_file(output_dir, plot_name)
        assert plot_path is not None and os.path.getsize(plot_path) > 0

    # Also verify evaluate_branch_checkpoint flags identity_independent_valid=False when overlap exists.
    _, _, test_ds, _ = load_audio_manifest_datasets(
        manifest_csv=fixtures["manifest_csv"],
        alignment_csv=fixtures["alignment_csv"],
        config=cfg,
    )
    leaky_eval_dir = str(tmp_path / "leaky_eval")
    leaky_eval = evaluate_branch_checkpoint(
        model_path=best_model_path,
        test_dataset=test_ds,
        output_dir=leaky_eval_dir,
        branch_name="audio_efficientnetb0",
        metadata={
            "dataset_name": "leaky_fixture",
            "identity_independent_valid": False,
            "overlapping_subjects": ["subj_0"],
        },
    )
    leaky_meta_path = _find_file(leaky_eval_dir, "experiment_metadata.json")
    if leaky_meta_path is not None:
        with open(leaky_meta_path, "r", encoding="utf-8") as f:
            assert json.load(f).get("identity_independent_valid") is False
    else:
        assert leaky_eval.get("identity_independent_valid") is False


# ---------------------------------------------------------------------------
# 4. inference.model_registry.ModelRegistry
# ---------------------------------------------------------------------------


def test_model_registry_honest_availability_and_no_untrained_fallback(tmp_path):
    """Verifies ModelRegistry reports visual available, audio disabled when null, and never builds untrained models."""
    from inference.model_registry import ModelRegistry

    config = load_config(os.path.join(PROJECT_ROOT, "config"))
    registry = ModelRegistry(config, project_root=PROJECT_ROOT)
    status = registry.get_status()

    visual_info = _extract_branch_info(status, "visual", "mobilenetv2")
    audio_info = _extract_branch_info(status, "audio", "efficientnetb0")

    assert visual_info.get("available") is True
    assert audio_info.get("available") is False
    assert "Model checkpoint unavailable" in str(audio_info.get("message", ""))
    assert registry.get_audio_model() is None
    assert registry.get_visual_model() is not None

    multimodal_info = status.get("multimodal", {})
    assert multimodal_info.get("enabled") is False

    # Missing visual checkpoint must also refuse to build an untrained model.
    empty_cfg = {
        "inference": {
            "models": {
                "mobilenetv2_path": str(tmp_path / "missing_mobilenet.keras"),
                "efficientnetb0_path": None,
                "allow_untrained_fallback": False,
            }
        }
    }
    empty_registry = ModelRegistry(empty_cfg, project_root=str(tmp_path))
    empty_status = empty_registry.get_status()
    assert _extract_branch_info(empty_status, "visual", "mobilenetv2").get("available") is False
    assert _extract_branch_info(empty_status, "audio", "efficientnetb0").get("available") is False
    assert empty_registry.get_visual_model() is None
    assert empty_registry.get_audio_model() is None


# ---------------------------------------------------------------------------
# 5. inference.predict_audio.predict_audio_deepfake
# ---------------------------------------------------------------------------


def test_predict_audio_deepfake_disabled_silent_and_active_model(tmp_path, monkeypatch):
    """Tests missing checkpoint, silent video, and active model (224,224,3) z-score spectrogram inference."""
    from inference.predict_audio import predict_audio_deepfake
    from training.models.audio_efficientnet import AudioEfficientNetBuilder

    base_config = load_config(os.path.join(PROJECT_ROOT, "config"))
    wav_path = _write_synthetic_wav(str(tmp_path / "test_tone.wav"), duration_sec=3.5, sample_rate=16000)

    # A) Missing checkpoint -> model_available=False, still extracts & segments audio.
    disabled_res = predict_audio_deepfake(wav_path, model=None, config=base_config)
    assert disabled_res["has_audio"] is True
    assert disabled_res["model_available"] is False
    assert disabled_res["audio_probability"] is None
    assert "Model checkpoint unavailable" in str(disabled_res.get("model_status", ""))
    assert len(disabled_res.get("segments", [])) >= 1
    assert "start_sec" in disabled_res["segments"][0]
    assert "end_sec" in disabled_res["segments"][0]

    # B) Silent MP4 video -> has_audio=False cleanly without crash.
    silent_mp4 = _write_face_video(str(tmp_path / "silent_face.mp4"), fps=10.0, num_frames=20, with_audio=False)
    silent_res = predict_audio_deepfake(silent_mp4, model=None, config=base_config)
    assert silent_res["has_audio"] is False
    assert silent_res["audio_probability"] is None
    assert silent_res.get("segments", []) == []

    # C) Active trained/built model on synthetic WAV + A/V MP4 using (224,224,3) z-score spectrograms.
    model_cfg = {
        "audio": dict(base_config.get("audio", {})),
        "model": {"weights": None, "fine_tune_layers": 0},
        "training": {"weights": None, "learning_rate": 1e-4, "head": {"dropout_rate": 0.0}},
    }
    audio_model = AudioEfficientNetBuilder(model_cfg).build()

    observed_batches: List[np.ndarray] = []
    orig_predict = audio_model.predict

    def _spy_predict(x, *args, **kwargs):
        arr = np.asarray(x, dtype=np.float32)
        observed_batches.append(arr)
        return orig_predict(x, *args, **kwargs)

    monkeypatch.setattr(audio_model, "predict", _spy_predict)

    av_mp4 = _write_face_video(str(tmp_path / "av_face.mp4"), fps=10.0, num_frames=35, with_audio=True)
    active_res = predict_audio_deepfake(av_mp4, model=audio_model, config=base_config)
    assert active_res["has_audio"] is True
    assert active_res["model_available"] is True
    assert 0.0 <= float(active_res["audio_probability"]) <= 1.0
    assert active_res["verdict"] in {"REAL", "DEEPFAKE", "UNCERTAIN / NEEDS REVIEW"}
    assert len(active_res.get("segments", [])) >= 1
    assert len(observed_batches) >= 1
    batch = observed_batches[0]
    assert batch.ndim == 4 and batch.shape[1:] == (224, 224, 3)
    assert batch.dtype == np.float32
    assert float(np.min(batch)) < -0.5 and float(np.max(batch)) > 1.0


# ---------------------------------------------------------------------------
# 6. Flask Dashboard APIs (web.app.create_app)
# ---------------------------------------------------------------------------


def test_flask_dashboard_m2_apis_and_workflows(tmp_path):
    """Tests /, /api/models/status, /api/experiments, async video/audio/silent workflows, and Demo Mode."""
    from web.app import create_app

    app = create_app(config_dir="config")
    client = app.test_client()

    # 1. Index & Model Status & Experiments
    assert client.get("/").status_code == 200

    res_status = client.get("/api/models/status")
    assert res_status.status_code == 200
    status_data = res_status.get_json()
    assert _extract_branch_info(status_data, "visual", "mobilenetv2").get("available") is True
    audio_status = _extract_branch_info(status_data, "audio", "efficientnetb0")
    assert audio_status.get("available") is False
    assert "Model checkpoint unavailable" in str(audio_status.get("message", ""))

    res_exps = client.get("/api/experiments")
    assert res_exps.status_code == 200
    assert isinstance(res_exps.get_json(), (dict, list))

    # 2. Video upload workflow with face + audio
    av_mp4 = _write_face_video(str(tmp_path / "api_av_face.mp4"), fps=10.0, num_frames=35, with_audio=True)
    with open(av_mp4, "rb") as vf:
        res_vid_job = client.post(
            "/api/investigate/video",
            data={"file": (vf, "api_av_face.mp4")},
            content_type="multipart/form-data",
        )
    assert res_vid_job.status_code in {200, 202}
    vid_job_id = res_vid_job.get_json()["job_id"]
    vid_job = _poll_job(client, vid_job_id)
    vid_result = vid_job.get("result") or vid_job

    assert vid_result.get("verdict") in {"REAL", "DEEPFAKE", "UNCERTAIN / NEEDS REVIEW"}
    sample_frames = vid_result.get("sample_frames") or (vid_result.get("visual") or {}).get("sample_frames") or []
    assert len(sample_frames) >= 1
    assert str(sample_frames[0].get("image_data_uri", "")).startswith("data:image/")

    vid_audio_ev = vid_result.get("audio_evidence") or vid_result.get("audio") or {}
    assert vid_audio_ev.get("has_audio") is True
    assert len(vid_audio_ev.get("waveform", [])) > 0
    assert str(vid_audio_ev.get("spectrogram_image_data_uri", "")).startswith("data:image/")

    # 3. Video upload workflow with missing/silent audio
    silent_mp4 = _write_face_video(str(tmp_path / "api_silent_face.mp4"), fps=10.0, num_frames=35, with_audio=False)
    with open(silent_mp4, "rb") as sf_handle:
        res_silent_job = client.post(
            "/api/investigate/video",
            data={"file": (sf_handle, "api_silent_face.mp4")},
            content_type="multipart/form-data",
        )
    assert res_silent_job.status_code in {200, 202}
    silent_job = _poll_job(client, res_silent_job.get_json()["job_id"])
    silent_result = silent_job.get("result") or silent_job
    silent_audio_ev = silent_result.get("audio_evidence") or silent_result.get("audio") or {}
    assert silent_audio_ev.get("has_audio") is False

    # 4. Audio upload workflow (honest disabled EfficientNetB0 + waveform + Mel-spectrogram)
    wav_path = _write_synthetic_wav(str(tmp_path / "api_audio.wav"), duration_sec=3.2, sample_rate=16000)
    with open(wav_path, "rb") as af:
        res_aud_job = client.post(
            "/api/investigate/audio",
            data={"file": (af, "api_audio.wav")},
            content_type="multipart/form-data",
        )
    assert res_aud_job.status_code in {200, 202}
    aud_job = _poll_job(client, res_aud_job.get_json()["job_id"])
    aud_result = aud_job.get("result") or aud_job
    aud_ev = aud_result.get("audio_evidence") or aud_result.get("audio") or aud_result
    assert aud_ev.get("has_audio") is True
    assert len(aud_ev.get("waveform", [])) > 0
    assert str(aud_ev.get("spectrogram_image_data_uri", "")).startswith("data:image/")
    assert aud_result.get("model_available") is False or (aud_result.get("audio") or {}).get("model_available") is False
    assert "Model checkpoint unavailable" in json.dumps(aud_result)

    # 5. Demo Mode (video and audio)
    for demo_mode in ("video", "audio"):
        res_demo = client.post(f"/api/demo/{demo_mode}")
        assert res_demo.status_code in {200, 202}
        demo_job = _poll_job(client, res_demo.get_json()["job_id"])
        demo_result = demo_job.get("result") or demo_job
        assert demo_result.get("demo_mode") is True or demo_job.get("demo_mode") is True

    # Clean up test scan history entries
    res_clear = client.post("/api/history/clear")
    assert res_clear.status_code == 200


def test_evaluation_loader_loads_real_experiment_results(tmp_path):
    """Verifies services.evaluation_loader lists and loads real evaluation metrics and plots without fabricating."""
    from services.evaluation_loader import list_experiments, load_experiment_details

    # Empty project root must honestly report unavailable rather than fabricating metrics.
    empty_details = load_experiment_details(str(tmp_path))
    assert empty_details.get("available") is False
    assert list_experiments(str(tmp_path)) == []

    exp_dir = tmp_path / "experiments" / "audio_eval_001"
    exp_dir.mkdir(parents=True)
    with open(exp_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "accuracy": 0.91,
                "precision": 0.90,
                "recall": 0.92,
                "f1_score": 0.91,
                "specificity": 0.90,
                "roc_auc": 0.95,
                "avg_latency_ms": 14.2,
            },
            f,
        )
    with open(exp_dir / "experiment_metadata.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "branch_name": "audio_efficientnetb0",
                "dataset_name": "asvspoof2019",
                "identity_independent_valid": True,
            },
            f,
        )
    plot_img = np.zeros((32, 32, 3), dtype=np.uint8)
    assert cv2.imwrite(str(exp_dir / "confusion_matrix.png"), plot_img)

    exps = list_experiments(str(tmp_path))
    assert len(exps) >= 1
    exp_id = exps[0].get("id") or exps[0].get("exp_id") or "audio_eval_001"
    details = load_experiment_details(str(tmp_path), exp_id)
    assert details.get("available") is True
    metrics_dict = details.get("metrics") or details
    meta_dict = details.get("metadata") or details
    assert metrics_dict["specificity"] == pytest.approx(0.90, abs=1e-6)
    assert meta_dict["identity_independent_valid"] is True

