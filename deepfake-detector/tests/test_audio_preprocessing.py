"""Unit tests for Milestone 1 audio, spectrogram, and multimodal manifest pipeline."""
import csv
import os
import subprocess
import sys
from typing import Any, Dict, List

import cv2
import numpy as np
import pytest
import soundfile as sf

# Ensure project root is in pythonpath
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common.audio_utils import (
    extract_audio_wav,
    get_ffmpeg_executable,
    probe_audio_stream,
)
from common.exceptions import DatasetError, PreprocessingError
from preprocessing.audio_extractor import segment_audio_aligned
from preprocessing.manifest import (
    MANIFEST_COLUMNS,
    assign_leakage_free_splits,
    build_asvspoof_manifest,
    build_fakeavceleb_manifest,
    validate_no_split_leakage,
    write_manifests,
)
from preprocessing.spectrogram import AudioSpectrogramPreprocessor, save_spectrogram


def _write_silent_video(path: str, fps: float = 20.0, num_frames: int = 90) -> str:
    """Writes a synthetic silent MP4 video using OpenCV."""
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (64, 64))
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for idx in range(num_frames):
            frame = np.full((64, 64, 3), (idx * 3) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _make_rich_waveform(
    duration_sec: float = 4.5,
    sample_rate: int = 16000,
    channels: int = 1,
) -> np.ndarray:
    """Generates a deterministic multi-tone + noise waveform for audio tests."""
    num_samples = int(round(duration_sec * sample_rate))
    t = np.linspace(0.0, duration_sec, num_samples, endpoint=False, dtype=np.float32)
    rng = np.random.default_rng(42)
    mono = (
        0.35 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1200.0 * t)
        + 0.05 * rng.normal(0.0, 1.0, size=num_samples)
    ).astype(np.float32)
    if channels == 1:
        return mono
    return np.stack([mono, 0.8 * mono], axis=1).astype(np.float32)


@pytest.fixture
def silent_video_path(tmp_path) -> str:
    """Fixture providing a 4.5s silent MP4 video (20 fps, 90 frames, no audio stream)."""
    return _write_silent_video(str(tmp_path / "silent.mp4"), fps=20.0, num_frames=90)


@pytest.fixture
def av_video_path(tmp_path) -> str:
    """Fixture providing a 4.5s synthetic A/V MP4 muxed via FFmpeg."""
    video_only = _write_silent_video(str(tmp_path / "video_only.mp4"), fps=20.0, num_frames=90)
    src_wav = str(tmp_path / "source_stereo_22k.wav")
    stereo_samples = _make_rich_waveform(duration_sec=4.5, sample_rate=22050, channels=2)
    sf.write(src_wav, stereo_samples, 22050)

    av_path = str(tmp_path / "synthetic_av.mp4")
    ffmpeg_exe = get_ffmpeg_executable()
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            video_only,
            "-i",
            src_wav,
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-shortest",
            av_path,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"FFmpeg muxing failed: {proc.stderr}"
    assert os.path.isfile(av_path) and os.path.getsize(av_path) > 0
    return av_path


def test_probe_and_extract_av_video(av_video_path, tmp_path):
    """Verifies FFmpeg probe detects audio and extract_audio_wav produces 16kHz mono WAV."""
    ffmpeg_exe = get_ffmpeg_executable()
    assert os.path.isfile(ffmpeg_exe)

    probe = probe_audio_stream(av_video_path)
    assert probe["has_audio"] is True
    assert probe["sample_rate"] == 22050
    assert probe["channels"] == 2
    assert probe["duration_seconds"] > 3.5
    assert probe["codec"] is not None

    out_wav = str(tmp_path / "extracted" / "audio_16k.wav")
    extracted = extract_audio_wav(av_video_path, out_wav, sample_rate=16000, mono=True)
    assert extracted["has_audio"] is True
    assert extracted["output_wav_path"] == out_wav
    assert extracted["sample_rate"] == 16000
    assert extracted["channels"] == 1
    assert os.path.isfile(out_wav)

    data, sr = sf.read(out_wav, dtype="float32", always_2d=False)
    assert sr == 16000
    assert data.ndim == 1
    assert data.size > 16000 * 3


def test_silent_video_handling(silent_video_path, tmp_path):
    """Verifies silent videos return has_audio=False and extract cleanly without crashing."""
    probe = probe_audio_stream(silent_video_path)
    assert probe["has_audio"] is False
    assert probe["sample_rate"] is None
    assert probe["channels"] is None
    assert probe["codec"] is None

    out_wav = tmp_path / "should_not_exist.wav"
    extracted = extract_audio_wav(silent_video_path, str(out_wav), sample_rate=16000, mono=True)
    assert extracted["has_audio"] is False
    assert extracted["output_wav_path"] is None
    assert not out_wav.exists()


def test_segment_audio_aligned_timestamps_and_padding(tmp_path):
    """Verifies segment_audio_aligned preserves exact timestamps, frame indices, and lengths."""
    wav_path = str(tmp_path / "aligned_5s.wav")
    waveform = _make_rich_waveform(duration_sec=5.0, sample_rate=16000, channels=1)
    sf.write(wav_path, waveform, 16000)

    # 100 frames at 20 fps = 5.0s exact -> windows [0.0, 3.0], [1.5, 4.5], [3.0, 5.0]
    segments = segment_audio_aligned(
        wav_path=wav_path,
        fps=20.0,
        total_frames=100,
        segment_seconds=3.0,
        hop_seconds=1.5,
        sample_rate=16000,
    )

    assert len(segments) == 3
    expected = [
        (0, 0.0, 3.0, 0, 60),
        (1, 1.5, 4.5, 30, 90),
        (2, 3.0, 5.0, 60, 100),
    ]
    for seg, (exp_idx, exp_start, exp_end, exp_f0, exp_f1) in zip(segments, expected):
        assert seg["segment_index"] == exp_idx
        assert seg["start_sec"] == pytest.approx(exp_start, abs=1e-5)
        assert seg["end_sec"] == pytest.approx(exp_end, abs=1e-5)
        assert seg["frame_start"] == exp_f0
        assert seg["frame_end"] == exp_f1
        assert seg["sample_rate"] == 16000
        assert isinstance(seg["samples"], np.ndarray)
        assert seg["samples"].dtype == np.float32
        assert seg["samples"].ndim == 1
        assert seg["samples"].shape == (48000,)

    # Tail window [3.0, 5.0] covers 2.0s (32000 samples) and zero-pads the remaining 1.0s
    assert np.allclose(segments[2]["samples"][32000:], 0.0)


def test_dedicated_audio_spectrogram_preprocessing(tmp_path):
    """Verifies AudioSpectrogramPreprocessor outputs (224, 224, 3) float32 per-channel z-score."""
    config = {
        "audio": {
            "sample_rate": 16000,
            "n_mels": 128,
            "n_fft": 1024,
            "hop_length": 256,
            "fmin": 20,
            "fmax": 8000,
            "top_db": 80.0,
            "target_height": 224,
            "target_width": 224,
            "channels": 3,
            "normalization": "per_channel_zscore",
        }
    }
    preprocessor = AudioSpectrogramPreprocessor(config)
    samples = _make_rich_waveform(duration_sec=3.0, sample_rate=16000, channels=1)

    log_mel = preprocessor.compute_log_mel(samples, sample_rate=16000)
    assert log_mel.ndim == 2
    assert log_mel.shape[0] == 128
    assert log_mel.dtype == np.float32

    tensor = preprocessor.to_efficientnet_input(samples, sample_rate=16000)
    assert tensor.shape == (224, 224, 3)
    assert tensor.dtype == np.float32

    # Per-channel z-score standardization (mean ~0, std ~1), NOT RGB [0, 1] scaling
    for ch in range(3):
        channel = tensor[:, :, ch]
        assert float(np.mean(channel)) == pytest.approx(0.0, abs=1e-4)
        assert float(np.std(channel)) == pytest.approx(1.0, abs=1e-4)
    assert float(np.min(tensor)) < 0.0
    assert float(np.max(tensor)) > 1.0

    saved_npy = save_spectrogram(tensor, str(tmp_path / "specs" / "seg_000.npy"))
    assert os.path.isfile(saved_npy)
    loaded = np.load(saved_npy)
    assert loaded.shape == (224, 224, 3)
    assert np.allclose(loaded, tensor, atol=1e-6)


def test_asvspoof_manifest_is_strictly_audio_only(tmp_path):
    """Verifies ASVspoof manifest sets has_video=False, has_audio=True, and None visual/multimodal labels."""
    audio_root = tmp_path / "asvspoof" / "flac"
    audio_root.mkdir(parents=True)
    for stem in ("LA_T_1001", "LA_T_1002", "LA_T_1003"):
        (audio_root / f"{stem}.flac").write_bytes(b"fLaC")

    protocol_path = tmp_path / "asvspoof" / "protocol.txt"
    protocol_path.write_text(
        "\n".join(
            [
                "LA_0079 LA_T_1001 - - bonafide",
                "LA_0079 LA_T_1002 - A01 spoof",
                "LA_0080 LA_T_1003 - A02 spoof",
            ]
        ),
        encoding="utf-8",
    )

    records = build_asvspoof_manifest(str(protocol_path), str(audio_root))
    assert len(records) == 3

    expected_labels = [0, 1, 1]
    for rec, exp_audio_lbl in zip(records, expected_labels):
        assert set(rec.keys()) == set(MANIFEST_COLUMNS)
        assert rec["dataset_source"] == "asvspoof"
        assert rec["has_video"] is False
        assert rec["has_audio"] is True
        assert rec["video_path"] == ""
        assert rec["visual_label"] is None
        assert rec["multimodal_label"] is None
        assert rec["audio_label"] == exp_audio_lbl


def test_fakeavceleb_manifest_separate_modality_labels(tmp_path):
    """Verifies FakeAVCeleb manifest tracks visual_label, audio_label, and multimodal_label separately."""
    root_dir = tmp_path / "FakeAVCeleb"
    root_dir.mkdir(parents=True)
    meta_csv = root_dir / "meta_data.csv"

    rows = [
        {"source": "id00001", "type": "RealVideo-RealAudio", "method": "real", "path": "RealVideo-RealAudio/id00001/001.mp4"},
        {"source": "id00002", "type": "RealVideo-FakeAudio", "method": "rtvc", "path": "RealVideo-FakeAudio/id00002/002.mp4"},
        {"source": "id00003", "type": "FakeVideo-RealAudio", "method": "faceswap", "path": "FakeVideo-RealAudio/id00003/003.mp4"},
        {"source": "id00004", "type": "FakeVideo-FakeAudio", "method": "wav2lip", "path": "FakeVideo-FakeAudio/id00004/004.mp4"},
    ]
    with open(meta_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["source", "type", "method", "path"])
        writer.writeheader()
        writer.writerows(rows)

    records = build_fakeavceleb_manifest(str(meta_csv), str(root_dir))
    assert len(records) == 4

    expected = [
        (0, 0, 0),
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 1),
    ]
    for rec, (exp_v, exp_a, exp_mm) in zip(records, expected):
        assert set(rec.keys()) == set(MANIFEST_COLUMNS)
        assert rec["dataset_source"] == "fakeavceleb"
        assert rec["has_video"] is True
        assert rec["has_audio"] is True
        assert rec["visual_label"] == exp_v
        assert rec["audio_label"] == exp_a
        assert rec["multimodal_label"] == exp_mm


def test_leakage_free_splits_and_manifest_writing(tmp_path):
    """Verifies zero subject/source_clip overlap across splits, leakage detection, and split CSV outputs."""
    records: List[Dict[str, Any]] = []
    # 12 independent subjects with multiple clips each
    for subj_idx in range(12):
        for clip_idx in range(2):
            records.append(
                {
                    "sample_id": f"fav_{subj_idx}_{clip_idx}",
                    "dataset_source": "fakeavceleb",
                    "subject_id": f"subj_{subj_idx:02d}",
                    "source_clip_id": f"clip_{subj_idx:02d}_{clip_idx}",
                    "video_path": f"/data/v_{subj_idx}_{clip_idx}.mp4",
                    "audio_path": "",
                    "has_video": True,
                    "has_audio": True,
                    "visual_label": subj_idx % 2,
                    "audio_label": 0,
                    "multimodal_label": subj_idx % 2,
                    "manipulation_method": "real" if subj_idx % 2 == 0 else "faceswap",
                    "split": "",
                }
            )

    # Transitive link: two different subjects sharing the same source_clip_id must stay together
    records.append(
        {
            "sample_id": "shared_clip_a",
            "dataset_source": "fakeavceleb",
            "subject_id": "subj_bridge_a",
            "source_clip_id": "shared_source_clip_99",
            "video_path": "/data/shared_a.mp4",
            "audio_path": "",
            "has_video": True,
            "has_audio": True,
            "visual_label": 1,
            "audio_label": 0,
            "multimodal_label": 1,
            "manipulation_method": "faceswap",
            "split": "",
        }
    )
    records.append(
        {
            "sample_id": "shared_clip_b",
            "dataset_source": "fakeavceleb",
            "subject_id": "subj_bridge_b",
            "source_clip_id": "shared_source_clip_99",
            "video_path": "/data/shared_b.mp4",
            "audio_path": "",
            "has_video": True,
            "has_audio": True,
            "visual_label": 0,
            "audio_label": 1,
            "multimodal_label": 1,
            "manipulation_method": "rtvc",
            "split": "",
        }
    )
    # Audio-only ASVspoof record to verify manifest filtering
    records.append(
        {
            "sample_id": "asv_001",
            "dataset_source": "asvspoof",
            "subject_id": "spk_asv_01",
            "source_clip_id": "LA_E_001",
            "video_path": "",
            "audio_path": "/data/LA_E_001.flac",
            "has_video": False,
            "has_audio": True,
            "visual_label": None,
            "audio_label": 1,
            "multimodal_label": None,
            "manipulation_method": "A01",
            "split": "",
        }
    )

    split_records = assign_leakage_free_splits(
        records, split_ratios={"train": 0.7, "val": 0.15, "test": 0.15}, seed=42
    )
    validate_no_split_leakage(split_records)

    splits_present = {r["split"] for r in split_records}
    assert splits_present == {"train", "val", "test"}

    # Explicitly verify 0 subject_id and 0 source_clip_id overlap across splits
    split_subjects: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    split_clips: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for rec in split_records:
        split_subjects[rec["split"]].add(rec["subject_id"])
        split_clips[rec["split"]].add(rec["source_clip_id"])

    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        assert split_subjects[left].isdisjoint(split_subjects[right])
        assert split_clips[left].isdisjoint(split_clips[right])

    # Write all 4 manifest CSVs and verify audio-only exclusion from visual/multimodal
    paths = write_manifests(split_records, str(tmp_path / "manifests"))
    assert set(paths.keys()) == {"master", "visual", "audio", "multimodal"}
    for path in paths.values():
        assert os.path.isfile(path)

    with open(paths["visual"], "r", encoding="utf-8", newline="") as f:
        visual_ids = {row["sample_id"] for row in csv.DictReader(f)}
    with open(paths["multimodal"], "r", encoding="utf-8", newline="") as f:
        mm_ids = {row["sample_id"] for row in csv.DictReader(f)}
    with open(paths["audio"], "r", encoding="utf-8", newline="") as f:
        audio_ids = {row["sample_id"] for row in csv.DictReader(f)}

    assert "asv_001" in audio_ids
    assert "asv_001" not in visual_ids
    assert "asv_001" not in mm_ids

    # Inject subject_id leakage -> DatasetError
    leaked_subject = [dict(r) for r in split_records]
    leaked_subject[0]["split"] = "train"
    leaked_subject[1]["split"] = "val"  # shares subj_00 with index 0
    with pytest.raises(DatasetError, match="subject_id leakage"):
        validate_no_split_leakage(leaked_subject)

    # Inject source_clip_id leakage across distinct subjects -> DatasetError
    leaked_clip = [dict(r) for r in split_records]
    bridge_indices = [i for i, r in enumerate(leaked_clip) if r["source_clip_id"] == "shared_source_clip_99"]
    leaked_clip[bridge_indices[0]]["split"] = "train"
    leaked_clip[bridge_indices[1]]["split"] = "test"
    with pytest.raises(DatasetError, match="source_clip_id leakage"):
        validate_no_split_leakage(leaked_clip)


def test_corrupt_and_missing_media_raise_preprocessing_error(tmp_path):
    """Verifies corrupt and non-existent media files raise PreprocessingError."""
    missing_video = str(tmp_path / "does_not_exist.mp4")
    with pytest.raises(PreprocessingError):
        probe_audio_stream(missing_video)
    with pytest.raises(PreprocessingError):
        extract_audio_wav(missing_video, str(tmp_path / "out.wav"))

    corrupt_video = tmp_path / "corrupt.mp4"
    corrupt_video.write_bytes(b"not a valid video container payload at all")
    with pytest.raises(PreprocessingError):
        probe_audio_stream(str(corrupt_video))
    with pytest.raises(PreprocessingError):
        extract_audio_wav(str(corrupt_video), str(tmp_path / "out_corrupt.wav"))

    with pytest.raises(PreprocessingError):
        segment_audio_aligned(str(tmp_path / "missing.wav"), fps=25.0, total_frames=25)
