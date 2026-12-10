"""Timestamp-aligned audio segmentation utilities."""
import logging
import os
from typing import Any, Dict, List

import librosa
import numpy as np
import soundfile as sf

from common.exceptions import PreprocessingError

logger = logging.getLogger(__name__)


def _load_wav_mono_float32(wav_path: str, target_sr: int) -> np.ndarray:
    """Loads a WAV/audio file as a 1D float32 array at ``target_sr`` Hz."""
    if not wav_path or not os.path.isfile(wav_path):
        raise PreprocessingError(f"Audio file not found: {wav_path}")

    try:
        samples, orig_sr = sf.read(wav_path, dtype="float32", always_2d=False)
    except Exception as exc:
        raise PreprocessingError(f"Failed to read audio file '{wav_path}': {exc}") from exc

    samples = np.asarray(samples, dtype=np.float32)
    if samples.ndim > 1:
        samples = np.mean(samples, axis=1, dtype=np.float32)

    if samples.size == 0:
        return samples

    if orig_sr != target_sr:
        samples = librosa.resample(samples, orig_sr=orig_sr, target_sr=target_sr).astype(
            np.float32, copy=False
        )

    return samples


def segment_audio_aligned(
    wav_path: str,
    fps: float,
    total_frames: int,
    segment_seconds: float = 3.0,
    hop_seconds: float = 1.5,
    sample_rate: int = 16000,
) -> List[Dict[str, Any]]:
    """Segments extracted audio into fixed-duration windows aligned with video frames.

    Preserves exact A/V timestamp and frame index alignment. Tail windows shorter
    than ``segment_seconds`` are zero-padded to ``int(round(segment_seconds * sample_rate))``
    samples while ``end_sec`` and ``frame_end`` stay clamped to the clip bounds.

    Args:
        wav_path: Path to the input WAV file.
        fps: Video frame rate (frames per second). Must be > 0 when ``total_frames > 0``.
        total_frames: Total video frame count (pass 0 for audio-only streams).
        segment_seconds: Window length in seconds.
        hop_seconds: Stride between consecutive windows in seconds.
        sample_rate: Target audio sample rate in Hz.

    Returns:
        List[Dict[str, Any]]: Ordered list of segment dictionaries containing
            'segment_index', 'start_sec', 'end_sec', 'frame_start', 'frame_end',
            'sample_rate', and 'samples' (1D float32 numpy array).

    Raises:
        PreprocessingError: If inputs are invalid or the WAV file cannot be read.
    """
    if segment_seconds <= 0 or hop_seconds <= 0 or sample_rate <= 0:
        raise PreprocessingError(
            "segment_seconds, hop_seconds, and sample_rate must all be positive."
        )
    if total_frames < 0:
        raise PreprocessingError(f"total_frames must be non-negative, got {total_frames}")
    if total_frames > 0 and fps <= 0:
        raise PreprocessingError(f"fps must be positive when total_frames > 0, got {fps}")

    samples = _load_wav_mono_float32(wav_path, target_sr=sample_rate)
    if samples.size == 0:
        return []

    audio_duration = samples.size / float(sample_rate)
    target_duration = (
        (total_frames / float(fps)) if (total_frames > 0 and fps > 0) else audio_duration
    )
    if target_duration <= 0:
        return []

    segment_samples = int(round(segment_seconds * sample_rate))
    hop_samples = int(round(hop_seconds * sample_rate))
    total_target_samples = int(round(target_duration * sample_rate))

    if segment_samples <= 0 or hop_samples <= 0:
        raise PreprocessingError("segment_seconds and hop_seconds produce empty sample windows.")

    segments: List[Dict[str, Any]] = []
    idx = 0
    while True:
        start_sample = idx * hop_samples
        if idx > 0 and start_sample >= total_target_samples:
            break

        raw_end_sample = start_sample + segment_samples
        start_sec = start_sample / float(sample_rate)
        end_sec = min(target_duration, raw_end_sample / float(sample_rate))

        chunk = samples[start_sample : min(samples.size, raw_end_sample)]
        if chunk.size < segment_samples:
            padded = np.zeros(segment_samples, dtype=np.float32)
            if chunk.size > 0:
                padded[: chunk.size] = chunk
            chunk = padded
        else:
            chunk = np.asarray(chunk, dtype=np.float32)

        if total_frames > 0:
            frame_start = min(total_frames, int(round(start_sec * fps)))
            frame_end = min(total_frames, int(round(end_sec * fps)))
        else:
            frame_start = 0
            frame_end = 0

        segments.append(
            {
                "segment_index": idx,
                "start_sec": round(float(start_sec), 6),
                "end_sec": round(float(end_sec), 6),
                "frame_start": int(frame_start),
                "frame_end": int(frame_end),
                "sample_rate": int(sample_rate),
                "samples": chunk,
            }
        )

        if raw_end_sample >= total_target_samples:
            break
        idx += 1

    return segments
