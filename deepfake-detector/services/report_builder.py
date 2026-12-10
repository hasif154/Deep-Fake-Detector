"""Structured forensic report builder combining visual and/or audio results honestly."""
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from inference.model_registry import DISABLED_CHECKPOINT_MESSAGE, MULTIMODAL_SCHEDULE_MESSAGE
from inference.utils import HONEST_SCOPE_DISCLAIMER, PROTOTYPE_LIMITATIONS

DEMO_MODE_NOTICE = "DEMO MODE: Synthetic/sample media — not real forensic evidence."


def build_forensic_report(
    display_name: str,
    visual_result: Optional[Dict[str, Any]] = None,
    audio_result: Optional[Dict[str, Any]] = None,
    audio_evidence: Optional[Dict[str, Any]] = None,
    model_status: Optional[Dict[str, Any]] = None,
    report_id: Optional[str] = None,
    analysis_timestamp: Optional[str] = None,
    demo_mode: bool = False,
    demo_notice: Optional[str] = None,
) -> Dict[str, Any]:
    """Combines actual visual and/or audio forensic outputs without fabricating fusion.

    Preserves all Milestone 1/existing report keys for backward compatibility while
    adding independent audio branch evidence, Milestone 3 multimodal schedule notice,
    and explicit Demo Mode tagging when applicable.
    """
    timestamp = analysis_timestamp or (
        (visual_result or {}).get("analyzed_at")
        or (visual_result or {}).get("analysis_timestamp")
        or (audio_result or {}).get("analysis_timestamp")
        or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    )

    v = visual_result or {}
    a = audio_result or {}
    ae = audio_evidence or {}

    if visual_result:
        input_type = v.get("input_type", "video")
        if input_type == "video":
            meta = v.get("video_metadata", {})
            sampled_frames = int(meta.get("sampled_frames", v.get("sampled_frames", 0)))
            detected_faces = int(meta.get("analyzed_faces", v.get("detected_faces", 0)))
            per_frame: List[Dict[str, Any]] = [
                {
                    "frame_number": rec.get("frame_number"),
                    "timestamp_seconds": rec.get("timestamp_seconds"),
                    "timestamp_str": rec.get("timestamp_str"),
                    "face_detected": rec.get("face_detected"),
                    "visual_probability": rec.get("fused_probability"),
                    "model_probabilities": rec.get("model_probabilities", {}),
                    "frame_classification": rec.get("frame_classification"),
                }
                for rec in v.get("frame_predictions", [])
            ]
        else:
            sampled_frames = 1
            detected_faces = 1 if v.get("face_detected") else 0
            per_frame = [
                {
                    "frame_number": 0,
                    "timestamp_seconds": 0.0,
                    "timestamp_str": "00:00.00",
                    "face_detected": bool(v.get("face_detected")),
                    "visual_probability": v.get("prediction_probability"),
                    "model_probabilities": v.get("model_probabilities", {}),
                    "frame_classification": (
                        v.get("verdict") if v.get("face_detected") else "NO_FACE"
                    ),
                }
            ]

        primary_verdict = v.get("verdict")
        primary_prob = v.get("prediction_probability")
        primary_conf = v.get("confidence")
        primary_amb = v.get("ambiguity_score")
        primary_label = v.get("score_label")
        primary_reason = v.get("reason")
        active_models = list(v.get("active_models", []))
        ensemble_mode = bool(v.get("ensemble_mode", False))
        model_availability = v.get("model_availability", {})
        aggregated_visual_score = v.get("aggregated_visual_score")
        aggregation_summary = v.get("aggregation")
        limitations = list(v.get("limitations", PROTOTYPE_LIMITATIONS))
        disclaimer = v.get("disclaimer", HONEST_SCOPE_DISCLAIMER)
    else:
        input_type = "audio"
        sampled_frames = 0
        detected_faces = 0
        per_frame = []
        primary_verdict = a.get("verdict", "MODEL UNAVAILABLE")
        primary_prob = a.get("audio_probability")
        primary_conf = a.get("confidence", 0.0)
        primary_amb = a.get("ambiguity_score", 100.0)
        primary_label = a.get("score_label", "Audio Inference Disabled")
        primary_reason = a.get("reason") or a.get("model_status") or DISABLED_CHECKPOINT_MESSAGE
        active_models = ["efficientnetb0"] if a.get("model_available") else []
        ensemble_mode = False
        model_availability = (model_status or {}).get("models", {})
        aggregated_visual_score = None
        aggregation_summary = a.get("aggregation")
        limitations = [
            "Audio branch analysis only; visual facial signals were not evaluated in this run.",
            MULTIMODAL_SCHEDULE_MESSAGE,
        ]
        disclaimer = a.get("disclaimer", HONEST_SCOPE_DISCLAIMER)

    has_audio = bool(
        a.get("has_audio")
        if "has_audio" in a
        else ae.get("has_audio", False)
    )
    audio_segments = a.get("segments") if a.get("segments") is not None else ae.get("segments", [])
    audio_model_available = bool(
        a.get("model_available")
        if "model_available" in a
        else (model_status or {}).get("audio", {}).get("available", False)
    )

    audio_branch = {
        "has_audio": has_audio,
        "model_available": audio_model_available,
        "model_status": a.get("model_status")
        or (
            "Trained audio checkpoint available."
            if audio_model_available
            else DISABLED_CHECKPOINT_MESSAGE
        ),
        "audio_probability": a.get("audio_probability"),
        "verdict": a.get("verdict") if audio_result else (
            "NO AUDIO STREAM"
            if not has_audio
            else ("MODEL UNAVAILABLE" if not audio_model_available else None)
        ),
        "sample_rate": ae.get("sample_rate") or a.get("sample_rate"),
        "duration_seconds": ae.get("duration_seconds") or a.get("duration_seconds"),
        "codec": ae.get("codec"),
        "segment_count": len(audio_segments),
        "segments": audio_segments,
        "reason": a.get("reason") or ae.get("message"),
    }

    visual_branch = (
        {
            "available": True,
            "verdict": v.get("verdict"),
            "aggregated_visual_score": aggregated_visual_score,
            "prediction_probability": v.get("prediction_probability"),
            "confidence": v.get("confidence"),
            "ambiguity_score": v.get("ambiguity_score"),
            "score_label": v.get("score_label"),
            "sampled_frames": sampled_frames,
            "detected_faces": detected_faces,
            "active_models": list(v.get("active_models", [])),
            "model_probabilities": v.get("model_probabilities", {}),
            "reason": v.get("reason"),
        }
        if visual_result
        else None
    )

    multimodal_status = (model_status or {}).get("multimodal") or {
        "enabled": False,
        "scheduled_milestone": "Milestone 3",
        "message": MULTIMODAL_SCHEDULE_MESSAGE,
    }

    effective_demo_notice = demo_notice or (DEMO_MODE_NOTICE if demo_mode else None)
    if demo_mode and effective_demo_notice not in limitations:
        limitations = [effective_demo_notice] + limitations

    return {
        "report_id": report_id or v.get("id") or a.get("id"),
        "input_filename": display_name,
        "input_type": input_type,
        "analysis_timestamp": timestamp,
        "demo_mode": bool(demo_mode),
        "demo_notice": effective_demo_notice,
        "active_models": active_models,
        "ensemble_mode": ensemble_mode,
        "model_availability": model_availability,
        "sampled_frames": sampled_frames,
        "detected_faces": detected_faces,
        "aggregated_visual_score": aggregated_visual_score,
        "prediction_probability": primary_prob,
        "final_verdict": primary_verdict,
        "confidence": primary_conf,
        "ambiguity_score": primary_amb,
        "score_label": primary_label,
        "per_frame_predictions": per_frame,
        "aggregation_summary": aggregation_summary,
        "visual_branch": visual_branch,
        "audio_branch": audio_branch,
        "multimodal_status": multimodal_status,
        "explanation": primary_reason,
        "limitations": limitations,
        "disclaimer": disclaimer,
    }
