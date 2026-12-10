"""Forensic media evidence extraction: frame overlays, waveform, Mel-spectrogram, and Demo A/V fixture."""
import base64
import io
import logging
import os
import subprocess
import tempfile
import wave
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from common.audio_utils import extract_audio_wav, get_ffmpeg_executable, probe_audio_stream
from common.exceptions import PreprocessingError
from common.file_utils import ensure_dir
from common.video_utils import get_video_info
from preprocessing.audio_extractor import _load_wav_mono_float32, segment_audio_aligned
from preprocessing.spectrogram import AudioSpectrogramPreprocessor

logger = logging.getLogger(__name__)

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_DEFAULT_SAMPLE_FACE = os.path.join(_PROJECT_ROOT, "outputs", "sample_tests", "sample_face.jpg")


def _select_sample_records(
    frame_predictions: List[Dict[str, Any]],
    max_frames: int,
) -> List[Dict[str, Any]]:
    """Selects up to max_frames representative records, prioritizing detected faces."""
    if not frame_predictions or max_frames <= 0:
        return []

    face_records = [rec for rec in frame_predictions if rec.get("face_detected")]
    pool = face_records if face_records else frame_predictions
    if len(pool) <= max_frames:
        return list(pool)

    indices = np.linspace(0, len(pool) - 1, max_frames, dtype=int)
    seen = set()
    selected: List[Dict[str, Any]] = []
    for idx in indices:
        if int(idx) not in seen:
            seen.add(int(idx))
            selected.append(pool[int(idx)])
    return selected


def _draw_overlay_and_encode(
    bgr_frame: np.ndarray,
    bbox: Optional[List[int]],
    classification: str,
    visual_prob: Optional[float],
    max_width: int = 360,
) -> Optional[str]:
    """Draws bounding box overlay and encodes a resized JPEG data URI."""
    annotated = bgr_frame.copy()
    if bbox and len(bbox) == 4:
        x, y, w, h = [int(v) for v in bbox]
        if classification == "REAL":
            color = (67, 160, 46)      # #2ea043 in BGR
        elif classification == "DEEPFAKE":
            color = (73, 81, 248)      # #f85149 in BGR
        else:
            color = (34, 153, 210)     # #d29922 in BGR

        cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
        if visual_prob is not None:
            label = f"{classification} ({visual_prob * 100:.1f}%)"
        else:
            label = classification or "FACE"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
        y_text = max(y - 6, th + 6)
        cv2.rectangle(annotated, (x, y_text - th - 6), (x + tw + 8, y_text + 3), color, -1)
        cv2.putText(
            annotated,
            label,
            (x + 4, y_text),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    h_img, w_img = annotated.shape[:2]
    if w_img > max_width and w_img > 0:
        scale = max_width / float(w_img)
        new_h = max(1, int(round(h_img * scale)))
        annotated = cv2.resize(annotated, (max_width, new_h), interpolation=cv2.INTER_AREA)

    ok, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    if not ok:
        return None
    b64 = base64.b64encode(buffer).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def extract_sample_frame_overlays(
    video_path: str,
    frame_predictions: Optional[List[Dict[str, Any]]] = None,
    max_frames: int = 6,
) -> List[Dict[str, Any]]:
    """Extracts up to max_frames JPEG thumbnails with face bounding-box overlays.

    Args:
        video_path: Path to the video file.
        frame_predictions: Frame prediction records from ``predict_video_deepfake``.
        max_frames: Maximum number of sample frame thumbnails to return.

    Returns:
        List of dicts containing ``frame_number``, ``timestamp_str``, ``face_detected``,
        ``visual_probability``, and ``image_data_uri``.
    """
    if not video_path or not os.path.isfile(video_path) or max_frames <= 0:
        return []

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        logger.warning("Unable to open video for sample frame overlays: %s", video_path)
        return []

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if fps <= 0:
            fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        if frame_predictions:
            selected_records = _select_sample_records(frame_predictions, max_frames=max_frames)
        else:
            if total_frames <= 0:
                return []
            idxs = np.linspace(0, max(0, total_frames - 1), min(max_frames, total_frames), dtype=int)
            selected_records = []
            for idx in dict.fromkeys(int(i) for i in idxs):
                ts = idx / fps
                selected_records.append(
                    {
                        "frame_number": idx,
                        "timestamp_seconds": round(ts, 3),
                        "timestamp_str": f"{int(ts // 60):02d}:{ts % 60:05.2f}",
                        "face_detected": False,
                        "bounding_box": None,
                        "fused_probability": None,
                        "frame_classification": "SAMPLED",
                    }
                )

        target_map: Dict[int, Dict[str, Any]] = {}
        for rec in selected_records:
            fnum = int(rec.get("frame_number", 0))
            if fnum >= 0 and fnum not in target_map:
                target_map[fnum] = rec

        if not target_map:
            return []

        max_target = max(target_map.keys())
        overlays: List[Dict[str, Any]] = []
        current_idx = 0

        while current_idx <= max_target:
            grabbed = cap.grab()
            if not grabbed:
                break
            if current_idx in target_map:
                ok, frame = cap.retrieve()
                if ok and frame is not None and frame.size > 0:
                    rec = target_map[current_idx]
                    visual_prob = rec.get("fused_probability")
                    if visual_prob is not None:
                        visual_prob = round(float(visual_prob), 4)
                    face_detected = bool(rec.get("face_detected", False))
                    classification = str(
                        rec.get("frame_classification")
                        or ("UNCERTAIN" if face_detected else "NO_FACE")
                    )
                    data_uri = _draw_overlay_and_encode(
                        frame,
                        bbox=rec.get("bounding_box"),
                        classification=classification,
                        visual_prob=visual_prob,
                    )
                    if data_uri:
                        ts_sec = rec.get("timestamp_seconds")
                        if ts_sec is None:
                            ts_sec = round(current_idx / fps, 3)
                        ts_str = rec.get("timestamp_str") or (
                            f"{int(ts_sec // 60):02d}:{ts_sec % 60:05.2f}"
                        )
                        overlays.append(
                            {
                                "frame_number": current_idx,
                                "timestamp_seconds": ts_sec,
                                "timestamp_str": ts_str,
                                "face_detected": face_detected,
                                "visual_probability": visual_prob,
                                "frame_classification": classification,
                                "image_data_uri": data_uri,
                            }
                        )
            current_idx += 1

        return overlays
    except Exception as exc:
        logger.warning("Failed extracting sample frame overlays from %s: %s", video_path, exc)
        return []
    finally:
        cap.release()


def _downsample_waveform(
    samples: np.ndarray,
    sample_rate: int,
    max_points: int = 200,
) -> List[Dict[str, float]]:
    """Downsamples 1D audio waveform into peak-preserving (time_sec, amplitude) points."""
    if samples.size == 0 or sample_rate <= 0:
        return []

    n_samples = samples.size
    n_points = min(max_points, n_samples)
    edges = np.linspace(0, n_samples, n_points + 1, dtype=int)
    waveform: List[Dict[str, float]] = []

    for i in range(n_points):
        start = int(edges[i])
        end = int(edges[i + 1])
        if end <= start:
            end = min(n_samples, start + 1)
        bucket = samples[start:end]
        if bucket.size == 0:
            continue
        peak_offset = int(np.argmax(np.abs(bucket)))
        amp = float(bucket[peak_offset])
        t_sec = (start + peak_offset) / float(sample_rate)
        waveform.append(
            {
                "time_sec": round(t_sec, 4),
                "amplitude": round(amp, 5),
            }
        )
    return waveform


def _render_dark_spectrogram_uri(
    samples: np.ndarray,
    sample_rate: int,
    config: Dict[str, Any],
) -> Optional[str]:
    """Renders a dark-themed log-Mel spectrogram PNG data URI using thread-safe FigureCanvasAgg."""
    if samples.size == 0:
        return None

    # Cap preview duration at 60 seconds to keep visualization crisp and fast
    max_preview_samples = int(60 * sample_rate)
    preview_samples = samples[:max_preview_samples] if samples.size > max_preview_samples else samples

    preprocessor = AudioSpectrogramPreprocessor(config)
    log_mel = preprocessor.compute_log_mel(preview_samples, sample_rate=sample_rate)
    duration_sec = preview_samples.size / float(sample_rate)
    effective_fmax = min(float(preprocessor.fmax), sample_rate / 2.0)

    fig = Figure(figsize=(7.5, 2.8), dpi=120, facecolor="#0d1117")
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111, facecolor="#161b22")

    im = ax.imshow(
        log_mel,
        origin="lower",
        aspect="auto",
        extent=[0.0, max(duration_sec, 0.01), float(preprocessor.fmin), effective_fmax],
        cmap="magma",
        interpolation="nearest",
    )
    ax.set_xlabel("Time (s)", color="#8b949e", fontsize=8.5)
    ax.set_ylabel("Frequency (Hz)", color="#8b949e", fontsize=8.5)
    ax.set_title("Log-Mel Spectrogram (dB)", color="#e6edf3", fontsize=9.5, pad=6)
    ax.tick_params(colors="#8b949e", labelsize=7.5)
    for spine in ax.spines.values():
        spine.set_color("#30363d")

    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.ax.tick_params(colors="#8b949e", labelsize=7)
    cbar.outline.set_edgecolor("#30363d")
    cbar.set_label("dB", color="#8b949e", fontsize=7.5)

    fig.tight_layout(pad=0.8)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor(), edgecolor="none")
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def extract_audio_evidence(
    media_path: str,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Probes and extracts waveform, Mel-spectrogram preview, and aligned segments from media.

    Works independently of whether an audio model checkpoint is available.
    Returns ``has_audio: False`` cleanly for silent videos.
    """
    cfg = config or {}
    audio_cfg = cfg.get("audio", {}) if isinstance(cfg, dict) else {}
    target_sr = int(audio_cfg.get("sample_rate", 16000))
    mono = bool(audio_cfg.get("mono", True))
    segment_seconds = float(audio_cfg.get("segment_seconds", 3.0))
    hop_seconds = float(audio_cfg.get("hop_seconds", 1.5))

    probe = probe_audio_stream(media_path)
    if not probe.get("has_audio"):
        return {
            "has_audio": False,
            "sample_rate": probe.get("sample_rate"),
            "channels": probe.get("channels"),
            "duration_seconds": round(float(probe.get("duration_seconds") or 0.0), 3),
            "codec": None,
            "waveform": [],
            "spectrogram_image_data_uri": None,
            "segments": [],
            "segment_count": 0,
            "message": "No audio stream detected in media.",
        }

    # Check if media also has a video stream for frame-aligned timestamps
    video_info = get_video_info(media_path)
    if video_info.get("valid") and video_info.get("fps", 0.0) > 0 and video_info.get("frame_count", 0) > 0:
        fps = float(video_info["fps"])
        total_frames = int(video_info["frame_count"])
    else:
        fps = 0.0
        total_frames = 0

    with tempfile.TemporaryDirectory(prefix="audio_evidence_") as tmp_dir:
        tmp_wav = os.path.join(tmp_dir, "extracted.wav")
        extract_info = extract_audio_wav(
            media_path, tmp_wav, sample_rate=target_sr, mono=mono
        )
        if not extract_info.get("has_audio") or not os.path.isfile(tmp_wav):
            return {
                "has_audio": False,
                "sample_rate": probe.get("sample_rate"),
                "channels": probe.get("channels"),
                "duration_seconds": round(float(probe.get("duration_seconds") or 0.0), 3),
                "codec": None,
                "waveform": [],
                "spectrogram_image_data_uri": None,
                "segments": [],
                "segment_count": 0,
                "message": "No audio stream detected in media.",
            }

        samples = _load_wav_mono_float32(tmp_wav, target_sr=target_sr)
        if samples.size == 0:
            return {
                "has_audio": False,
                "sample_rate": target_sr,
                "channels": 1 if mono else probe.get("channels"),
                "duration_seconds": 0.0,
                "codec": probe.get("codec"),
                "waveform": [],
                "spectrogram_image_data_uri": None,
                "segments": [],
                "segment_count": 0,
                "message": "Audio stream is empty (0 samples).",
            }

        waveform = _downsample_waveform(samples, sample_rate=target_sr, max_points=200)
        spectrogram_uri = _render_dark_spectrogram_uri(samples, sample_rate=target_sr, config=cfg)

        raw_segments = segment_audio_aligned(
            tmp_wav,
            fps=fps,
            total_frames=total_frames,
            segment_seconds=segment_seconds,
            hop_seconds=hop_seconds,
            sample_rate=target_sr,
        )
        segments_meta = [
            {
                "segment_index": int(seg["segment_index"]),
                "start_sec": float(seg["start_sec"]),
                "end_sec": float(seg["end_sec"]),
                "frame_start": int(seg["frame_start"]),
                "frame_end": int(seg["frame_end"]),
                "sample_rate": int(seg["sample_rate"]),
            }
            for seg in raw_segments
        ]

        actual_duration = samples.size / float(target_sr)
        return {
            "has_audio": True,
            "sample_rate": target_sr,
            "channels": 1 if mono else probe.get("channels"),
            "duration_seconds": round(
                float(probe.get("duration_seconds") or actual_duration), 3
            ),
            "codec": probe.get("codec") or extract_info.get("codec"),
            "waveform": waveform,
            "spectrogram_image_data_uri": spectrogram_uri,
            "segments": segments_meta,
            "segment_count": len(segments_meta),
            "message": f"Extracted {len(segments_meta)} aligned audio segment(s) at {target_sr} Hz.",
        }


def _create_fallback_face_frame(width: int = 240, height: int = 240) -> np.ndarray:
    """Creates a simple deterministic fallback frame if sample_face.jpg is absent."""
    frame = np.full((height, width, 3), 210, dtype=np.uint8)
    cv2.ellipse(frame, (width // 2, height // 2), (65, 85), 0, 0, 360, (175, 195, 225), -1)
    cv2.circle(frame, (width // 2 - 25, height // 2 - 20), 8, (40, 40, 40), -1)
    cv2.circle(frame, (width // 2 + 25, height // 2 - 20), 8, (40, 40, 40), -1)
    cv2.ellipse(frame, (width // 2, height // 2 + 28), (22, 10), 0, 0, 180, (70, 70, 90), 2)
    return frame


def ensure_demo_av_sample(demo_dir: str) -> str:
    """Generates and caches a deterministic synthetic A/V MP4 for Demo Mode.

    Combines ``sample_face.jpg`` frames with a 440Hz + 1200Hz multi-tone WAV track
    muxed via FFmpeg so Demo Mode demonstrates both face detection and audio evidence.
    """
    ensure_dir(demo_dir)
    output_mp4 = os.path.join(demo_dir, "demo_av_sample.mp4")

    if os.path.isfile(output_mp4) and os.path.getsize(output_mp4) > 0:
        try:
            probe = probe_audio_stream(output_mp4)
            vinfo = get_video_info(output_mp4)
            if probe.get("has_audio") and vinfo.get("valid"):
                return output_mp4
        except PreprocessingError:
            pass

    face_frame = cv2.imread(_DEFAULT_SAMPLE_FACE) if os.path.isfile(_DEFAULT_SAMPLE_FACE) else None
    if face_frame is None:
        face_frame = _create_fallback_face_frame()

    h, w = face_frame.shape[:2]
    # Ensure even dimensions for H.264 compatibility
    even_w = w if w % 2 == 0 else w - 1
    even_h = h if h % 2 == 0 else h - 1
    if (even_w, even_h) != (w, h):
        face_frame = cv2.resize(face_frame, (even_w, even_h), interpolation=cv2.INTER_AREA)

    fps = 10.0
    duration_sec = 3.5
    num_frames = int(round(fps * duration_sec))
    sample_rate = 16000

    ffmpeg_exe = get_ffmpeg_executable()

    with tempfile.TemporaryDirectory(prefix="demo_av_build_") as tmp_dir:
        silent_mp4 = os.path.join(tmp_dir, "silent.mp4")
        tone_wav = os.path.join(tmp_dir, "tone.wav")

        writer = cv2.VideoWriter(
            silent_mp4,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (even_w, even_h),
        )
        if not writer.isOpened():
            raise PreprocessingError("Could not initialize OpenCV VideoWriter for Demo A/V sample.")

        try:
            for _ in range(num_frames):
                writer.write(face_frame)
        finally:
            writer.release()

        # Deterministic 440Hz + 1200Hz multi-tone audio with gentle amplitude envelope
        n_samples = int(round(duration_sec * sample_rate))
        t = np.arange(n_samples, dtype=np.float32) / float(sample_rate)
        envelope = 0.65 + 0.35 * np.sin(2.0 * np.pi * 1.5 * t)
        signal = envelope * (
            0.35 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.22 * np.sin(2.0 * np.pi * 1200.0 * t)
        )
        pcm = np.clip(signal * 32767.0, -32768, 32767).astype(np.int16)

        with wave.open(tone_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(pcm.tobytes())

        # Try H.264 first for broad HTML5 <video> playback, fallback to mp4v stream copy
        cmd_h264 = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            silent_mp4,
            "-i",
            tone_wav,
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-shortest",
            output_mp4,
        ]
        proc = subprocess.run(cmd_h264, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        if proc.returncode != 0 or not os.path.isfile(output_mp4) or os.path.getsize(output_mp4) == 0:
            cmd_copy = [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                silent_mp4,
                "-i",
                tone_wav,
                "-c:v",
                "copy",
                "-c:a",
                "aac",
                "-shortest",
                output_mp4,
            ]
            proc2 = subprocess.run(
                cmd_copy,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                check=False,
            )
            if proc2.returncode != 0 or not os.path.isfile(output_mp4) or os.path.getsize(output_mp4) == 0:
                raise PreprocessingError(
                    f"Failed to mux demo A/V sample with FFmpeg: {proc2.stderr.strip()}"
                )

    return output_mp4
