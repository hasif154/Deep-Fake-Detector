"""Deepfake prediction module for audio files and extracted video audio tracks."""
import logging
import os
import tempfile
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from common.audio_utils import extract_audio_wav, probe_audio_stream
from common.exceptions import PreprocessingError
from common.video_utils import get_video_info
from inference.utils import (
    compute_verdict_scores,
    inspect_configured_models,
    load_prediction_model,
)
from preprocessing.audio_extractor import segment_audio_aligned
from preprocessing.spectrogram import AudioSpectrogramPreprocessor

logger = logging.getLogger(__name__)

_AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}

MODEL_UNAVAILABLE_STATUS = "Model checkpoint unavailable — inference disabled."
AUDIO_SCOPE_DISCLAIMER = (
    "Audio forensic assessment is based on an EfficientNetB0 classifier trained on "
    "log-Mel spectrogram features. It evaluates acoustic spoofing artifacts only and "
    "does not perform cross-modal lip-sync or visual verification."
)


def _resolve_audio_model(
    model: Optional[Any],
    config: Dict[str, Any],
) -> Tuple[Optional[Any], bool, str, Optional[str]]:
    """Resolves a provided or configured audio checkpoint without building untrained models."""
    if model is not None:
        return model, True, "Loaded provided audio model.", None

    availability = inspect_configured_models(config)
    eff_info = availability.get("efficientnetb0", {})
    raw_path = eff_info.get("configured_path")
    resolved_path = eff_info.get("resolved_path")

    candidate_path: Optional[str] = None
    if resolved_path and os.path.isfile(resolved_path):
        candidate_path = resolved_path
    elif isinstance(raw_path, str) and raw_path and os.path.isfile(raw_path):
        candidate_path = os.path.abspath(raw_path)

    if not candidate_path:
        return None, False, MODEL_UNAVAILABLE_STATUS, resolved_path

    loaded_model = load_prediction_model(candidate_path)
    return (
        loaded_model,
        True,
        f"Loaded trained audio checkpoint ({os.path.basename(candidate_path)}).",
        candidate_path,
    )


def _aggregate_audio_segments(
    probs: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[float, Dict[str, Any]]:
    """Aggregates segment-level audio spoof probabilities into a clip-level score."""
    inf_cfg = config.get("inference", {})
    agg_cfg = inf_cfg.get("aggregation", {})
    method = str(agg_cfg.get("method", "top_k_suspicious"))
    top_k_ratio = float(agg_cfg.get("top_k_ratio", 0.25))

    count = int(probs.size)
    if count == 0:
        return 0.0, {
            "mean_probability": None,
            "max_probability": None,
            "aggregated_probability": None,
            "analyzed_segments": 0,
            "aggregation_method": method,
            "top_k_count": 0,
        }

    mean_prob = float(np.mean(probs))
    max_prob = float(np.max(probs))

    if method == "max":
        agg_prob = max_prob
        top_k_count = 1
    elif method == "top_k_suspicious":
        sorted_probs = sorted(probs.tolist(), reverse=True)
        top_k_count = max(1, int(np.ceil(count * top_k_ratio)))
        agg_prob = float(np.mean(sorted_probs[:top_k_count]))
    else:  # 'mean'
        agg_prob = mean_prob
        top_k_count = count

    return agg_prob, {
        "mean_probability": mean_prob,
        "max_probability": max_prob,
        "aggregated_probability": agg_prob,
        "analyzed_segments": count,
        "aggregation_method": method,
        "top_k_count": top_k_count,
    }


def _no_audio_response(
    media_path: str,
    timestamp_utc: str,
    probe: Dict[str, Any],
    model_available: bool,
    model_status: str,
    checkpoint_path: Optional[str],
    agg_method: str,
) -> Dict[str, Any]:
    """Builds a structured response when media contains no audio stream."""
    return {
        "input_type": "audio",
        "media_path": media_path,
        "analysis_timestamp": timestamp_utc,
        "has_audio": False,
        "model_available": model_available,
        "model_status": model_status,
        "checkpoint_path": checkpoint_path,
        "audio_metadata": probe,
        "audio_probability": None,
        "prediction_probability": None,
        "verdict": "UNCERTAIN / NEEDS REVIEW",
        "confidence": 0.0,
        "ambiguity_score": 100.0,
        "uncertainty_score": 100.0,
        "score_label": "No Audio Evidence",
        "segments": [],
        "aggregation": {
            "mean_probability": None,
            "max_probability": None,
            "aggregated_probability": None,
            "analyzed_segments": 0,
            "aggregation_method": agg_method,
            "top_k_count": 0,
        },
        "reason": "No audio stream present in media.",
        "disclaimer": AUDIO_SCOPE_DISCLAIMER,
    }


def predict_audio_deepfake(
    media_path: str,
    model: Optional[Any] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Runs audio deepfake inference on an audio file or a video file's audio track.

    Supports audio files (``.wav``, ``.flac``, ``.mp3``, ``.m4a``, ``.ogg``) and
    video containers (extracting a 16kHz mono PCM WAV into a temporary directory
    that is cleaned up automatically). Never instantiates an untrained model when
    no trained ``efficientnetb0_path`` checkpoint is present on disk.

    Args:
        media_path: Path to the input audio or video file.
        model: Optional pre-loaded Keras model or callable mock model.
        config: Optional system configuration dictionary.

    Returns:
        Dict[str, Any]: Structured forensic result dictionary.

    Raises:
        PreprocessingError: If ``media_path`` is missing or corrupt/unreadable.
    """
    if config is None:
        from common.config import load_config

        config = load_config("config")

    if not media_path or not os.path.isfile(media_path):
        raise PreprocessingError(f"Media file not found: {media_path}")

    audio_cfg = config.get("audio", {})
    inf_cfg = config.get("inference", {})
    agg_cfg = inf_cfg.get("aggregation", {})
    unc_cfg = inf_cfg.get("uncertainty", {})

    sample_rate = int(audio_cfg.get("sample_rate", 16000))
    mono = bool(audio_cfg.get("mono", True))
    segment_seconds = float(audio_cfg.get("segment_seconds", 3.0))
    hop_seconds = float(audio_cfg.get("hop_seconds", 1.5))
    agg_method = str(agg_cfg.get("method", "top_k_suspicious"))

    real_threshold = float(unc_cfg.get("real_threshold", 0.35))
    fake_threshold = float(unc_cfg.get("fake_threshold", 0.65))
    batch_size = int(
        inf_cfg.get("audio", {}).get(
            "batch_size", inf_cfg.get("video", {}).get("batch_size", 16)
        )
    )

    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    active_model, model_available, model_status, checkpoint_path = _resolve_audio_model(
        model=model, config=config
    )

    ext = os.path.splitext(media_path)[1].lower()
    fps = 0.0
    total_frames = 0
    if ext not in _AUDIO_EXTENSIONS:
        try:
            vinfo = get_video_info(media_path)
            if vinfo.get("valid"):
                fps = float(vinfo.get("fps", 0.0))
                total_frames = int(vinfo.get("frame_count", 0))
        except Exception as exc:
            logger.debug("Video metadata lookup skipped for %s: %s", media_path, exc)

    probe = probe_audio_stream(media_path)
    if not probe.get("has_audio", False):
        logger.info("No audio stream present in media: %s", media_path)
        return _no_audio_response(
            media_path=media_path,
            timestamp_utc=timestamp_utc,
            probe=probe,
            model_available=model_available,
            model_status=model_status,
            checkpoint_path=checkpoint_path,
            agg_method=agg_method,
        )

    preprocessor = AudioSpectrogramPreprocessor(config)

    with tempfile.TemporaryDirectory(prefix="df_audio_inf_") as tmp_dir:
        tmp_wav = os.path.join(tmp_dir, "audio_16k.wav")
        extract_meta = extract_audio_wav(
            video_path=media_path,
            output_wav_path=tmp_wav,
            sample_rate=sample_rate,
            mono=mono,
        )
        if not extract_meta.get("has_audio", False) or not os.path.isfile(tmp_wav):
            return _no_audio_response(
                media_path=media_path,
                timestamp_utc=timestamp_utc,
                probe=probe,
                model_available=model_available,
                model_status=model_status,
                checkpoint_path=checkpoint_path,
                agg_method=agg_method,
            )

        raw_segments = segment_audio_aligned(
            wav_path=tmp_wav,
            fps=fps,
            total_frames=total_frames,
            segment_seconds=segment_seconds,
            hop_seconds=hop_seconds,
            sample_rate=sample_rate,
        )
        if not raw_segments:
            return _no_audio_response(
                media_path=media_path,
                timestamp_utc=timestamp_utc,
                probe=probe,
                model_available=model_available,
                model_status=model_status,
                checkpoint_path=checkpoint_path,
                agg_method=agg_method,
            )

        audio_metadata = {
            **probe,
            "sample_rate": sample_rate,
            "channels": 1 if mono else probe.get("channels"),
            "total_segments": len(raw_segments),
        }

        if not model_available or active_model is None:
            segment_records = [
                {
                    "segment_index": int(seg["segment_index"]),
                    "start_sec": float(seg["start_sec"]),
                    "end_sec": float(seg["end_sec"]),
                    "frame_start": int(seg.get("frame_start", 0)),
                    "frame_end": int(seg.get("frame_end", 0)),
                    "audio_probability": None,
                    "segment_classification": "MODEL_UNAVAILABLE",
                }
                for seg in raw_segments
            ]
            return {
                "input_type": "audio",
                "media_path": media_path,
                "analysis_timestamp": timestamp_utc,
                "has_audio": True,
                "model_available": False,
                "model_status": MODEL_UNAVAILABLE_STATUS,
                "checkpoint_path": checkpoint_path,
                "audio_metadata": audio_metadata,
                "audio_probability": None,
                "prediction_probability": None,
                "verdict": "MODEL UNAVAILABLE",
                "confidence": 0.0,
                "ambiguity_score": 100.0,
                "uncertainty_score": 100.0,
                "score_label": "Model Unavailable",
                "segments": segment_records,
                "aggregation": {
                    "mean_probability": None,
                    "max_probability": None,
                    "aggregated_probability": None,
                    "analyzed_segments": 0,
                    "aggregation_method": agg_method,
                    "top_k_count": 0,
                },
                "reason": (
                    "Audio extracted and segmented, but no trained EfficientNetB0 audio "
                    "checkpoint is configured — inference disabled."
                ),
                "disclaimer": AUDIO_SCOPE_DISCLAIMER,
            }

        # Preprocess each segment with the exact training spectrogram pipeline:
        # (224, 224, 3) float32 per-channel z-score normalized tensors.
        spec_tensors = np.stack(
            [
                preprocessor.to_efficientnet_input(
                    seg["samples"], sample_rate=sample_rate
                )
                for seg in raw_segments
            ],
            axis=0,
        ).astype(np.float32)

    preds_list: List[np.ndarray] = []
    for start_idx in range(0, len(spec_tensors), batch_size):
        batch = spec_tensors[start_idx : start_idx + batch_size]
        if hasattr(active_model, "predict"):
            pred = active_model.predict(batch, verbose=0)
        elif callable(active_model):
            pred = active_model(batch)
        else:
            raise ValueError("Audio model must implement .predict() or be callable.")
        preds_list.append(np.asarray(pred, dtype=np.float32).reshape(-1))

    segment_probs = (
        np.clip(np.concatenate(preds_list, axis=0), 0.0, 1.0)
        if preds_list
        else np.array([], dtype=np.float32)
    )

    segment_records: List[Dict[str, Any]] = []
    for seg, prob in zip(raw_segments, segment_probs):
        prob_val = float(prob)
        if prob_val > fake_threshold:
            seg_class = "DEEPFAKE"
        elif prob_val < real_threshold:
            seg_class = "REAL"
        else:
            seg_class = "UNCERTAIN"
        segment_records.append(
            {
                "segment_index": int(seg["segment_index"]),
                "start_sec": float(seg["start_sec"]),
                "end_sec": float(seg["end_sec"]),
                "frame_start": int(seg.get("frame_start", 0)),
                "frame_end": int(seg.get("frame_end", 0)),
                "audio_probability": prob_val,
                "segment_classification": seg_class,
            }
        )

    agg_prob, agg_summary = _aggregate_audio_segments(segment_probs, config)

    if agg_prob < real_threshold:
        verdict = "REAL"
        reason = (
            f"Low audio spoof probability ({agg_prob:.3f} < {real_threshold:.2f}) "
            f"across {len(segment_records)} segment(s). Acoustic profile consistent with authentic speech."
        )
    elif agg_prob > fake_threshold:
        verdict = "DEEPFAKE"
        reason = (
            f"High audio spoof probability ({agg_prob:.3f} > {fake_threshold:.2f}) "
            f"across {len(segment_records)} segment(s). Detected synthetic/spoofed acoustic artifacts."
        )
    else:
        verdict = "UNCERTAIN / NEEDS REVIEW"
        reason = (
            f"Marginal audio spoof probability ({agg_prob:.3f}) lies in the ambiguous "
            f"range [{real_threshold:.2f}, {fake_threshold:.2f}]. Manual review recommended."
        )

    scores = compute_verdict_scores(
        verdict=verdict,
        fused_prob=agg_prob,
        face_count=len(segment_records),
    )

    return {
        "input_type": "audio",
        "media_path": media_path,
        "analysis_timestamp": timestamp_utc,
        "has_audio": True,
        "model_available": True,
        "model_status": model_status,
        "checkpoint_path": checkpoint_path,
        "audio_metadata": audio_metadata,
        "audio_probability": float(agg_prob),
        "prediction_probability": scores["prediction_probability"],
        "verdict": verdict,
        "confidence": float(scores["confidence"]),
        "ambiguity_score": float(scores["ambiguity_score"]),
        "uncertainty_score": float(scores["uncertainty_score"]),
        "score_label": scores["score_label"],
        "segments": segment_records,
        "aggregation": agg_summary,
        "reason": reason,
        "disclaimer": AUDIO_SCOPE_DISCLAIMER,
    }
