"""Deepfake prediction module for videos."""
import os
import logging
from typing import Any, Dict, List, Optional, Tuple, Union
import cv2
import numpy as np
import tensorflow as tf

from common.video_utils import get_video_info
from common.exceptions import FrameExtractionError
from preprocessing.face_detector import FaceDetector
from preprocessing.face_cropper import crop_face
from preprocessing.image_resizer import resize_image
from inference.predict_image import InferenceResult
from datetime import datetime, timezone
from inference.utils import (
    load_ensemble_models,
    inspect_configured_models,
    compute_verdict_scores,
    fuse_probabilities,
    aggregate_frame_predictions,
    evaluate_forensic_uncertainty,
    HONEST_SCOPE_DISCLAIMER,
    PROTOTYPE_LIMITATIONS,
)

logger = logging.getLogger(__name__)


def predict_video_deepfake(
    video_path: str,
    model: Optional[Any] = None,
    config: Optional[Dict[str, Any]] = None
) -> InferenceResult:
    """Runs end-to-end deepfake video inference pipeline.
    
    Required Flow:
        Video → frame sampling → MediaPipe face detection → face crop →
        model prediction → probability fusion → video-level aggregation →
        uncertainty forensic evaluation.
        
    Preserves:
        frame_number, timestamp_seconds, timestamp_str, per-model probability,
        fused probability, and frame classification.
        
    Args:
        video_path: Path to the input video file.
        model: Optional single Keras model or dictionary of ensemble models.
               If None, loads the configured ensemble models.
        config: System configuration dictionary.
        
    Returns:
        InferenceResult: Detailed dictionary containing:
            - 'input_type': 'video'
            - 'video_path': str
            - 'video_metadata': Dict[str, Any]
            - 'frame_predictions': List[Dict[str, Any]]
            - 'aggregation': Dict[str, Any]
            - 'model_probabilities': Dict[str, float] (averaged across faces)
            - 'fused_probability': float
            - 'verdict': 'REAL', 'DEEPFAKE', or 'UNCERTAIN / NEEDS REVIEW'
            - 'confidence': float (percentage)
            - 'reason': str
            - 'disclaimer': str
            
    Raises:
        FrameExtractionError: If video file does not exist or cannot be read.
    """
    if config is None:
        from common.config import load_config
        config = load_config("config")
        
    inf_cfg = config.get("inference", {})
    vid_cfg = inf_cfg.get("video", {})
    fusion_cfg = inf_cfg.get("fusion", {})
    unc_cfg = inf_cfg.get("uncertainty", {})
    
    frame_skip = int(vid_cfg.get("frame_skip", 10))
    target_width = int(vid_cfg.get("target_width", 224))
    target_height = int(vid_cfg.get("target_height", 224))
    min_face_size = int(vid_cfg.get("min_face_size", 30))
    crop_padding = float(vid_cfg.get("crop_padding", 0.15))
    batch_size = int(vid_cfg.get("batch_size", 16))
    
    fusion_method = fusion_cfg.get("method", "weighted_average")
    weights = fusion_cfg.get("weights", None)
    real_threshold = float(unc_cfg.get("real_threshold", 0.35))
    fake_threshold = float(unc_cfg.get("fake_threshold", 0.65))

    # 1. Validate Video File
    video_info = get_video_info(video_path)
    if not video_info["valid"] or not os.path.exists(video_path):
        raise FrameExtractionError(f"Invalid, missing, or unopenable video file: {video_path}")
        
    fps = video_info["fps"] if video_info["fps"] > 0 else 30.0
    total_frames = video_info["frame_count"]
    duration_sec = video_info["duration_seconds"]
    
    logger.info(
        f"Starting video inference on {video_path}: "
        f"{total_frames} frames, {fps:.1f} FPS, {duration_sec:.2f}s, frame_skip={frame_skip}"
    )

    # 2. Resolve Models
    models: Dict[str, tf.keras.Model] = {}
    if model is None:
        models = load_ensemble_models(config)
    elif isinstance(model, dict):
        models = model
    elif isinstance(model, tf.keras.Model):
        model_name = getattr(model, "name", "custom_model").lower()
        models[model_name] = model
    else:
        models["model"] = model

    # 3. Frame Sampling and Face Detection
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FrameExtractionError(f"OpenCV could not open video capture for: {video_path}")

    frame_records: List[Dict[str, Any]] = []
    face_crops: List[np.ndarray] = []
    face_frame_indices: List[int] = []  # Indices into frame_records that contain detected faces
    
    frame_idx = 0
    sampled_count = 0
    
    try:
        with FaceDetector(min_detection_confidence=0.5) as detector:
            while True:
                success, frame = cap.read()
                if not success:
                    break
                    
                if frame_idx % frame_skip == 0:
                    sampled_count += 1
                    timestamp_sec = frame_idx / fps
                    timestamp_str = f"{int(timestamp_sec // 60):02d}:{timestamp_sec % 60:05.2f}"
                    
                    if frame is None or frame.size == 0:
                        frame_idx += 1
                        continue
                        
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    face_box = detector.detect_largest_face(rgb_frame, min_face_size=min_face_size)
                    
                    record = {
                        "frame_number": frame_idx,
                        "timestamp_seconds": round(timestamp_sec, 3),
                        "timestamp_str": timestamp_str,
                        "face_detected": face_box is not None,
                        "bounding_box": face_box,
                        "model_probabilities": {},
                        "fused_probability": None,
                        "frame_classification": "NO_FACE"
                    }
                    
                    if face_box is not None:
                        cropped = crop_face(rgb_frame, face_box, padding=crop_padding)
                        resized = resize_image(cropped, target_width=target_width, target_height=target_height)
                        normalized = resized.astype(np.float32) / 255.0
                        
                        face_crops.append(normalized)
                        face_frame_indices.append(len(frame_records))
                        
                    frame_records.append(record)
                    
                frame_idx += 1
    finally:
        cap.release()

    analyzed_faces_count = len(face_crops)
    logger.info(
        f"Sampled {sampled_count} frames from {video_path}; "
        f"detected faces in {analyzed_faces_count} frames."
    )

    # 4. Batched Model Inference on Detected Faces
    if analyzed_faces_count > 0:
        face_array = np.array(face_crops, dtype=np.float32)
        
        # Dictionary to store per-model predictions across all face frames
        all_model_preds: Dict[str, np.ndarray] = {}
        for name, m in models.items():
            try:
                preds_list = []
                for start_idx in range(0, analyzed_faces_count, batch_size):
                    batch = face_array[start_idx:start_idx + batch_size]
                    if hasattr(m, "predict"):
                        p = m.predict(batch, verbose=0)
                    elif callable(m):
                        p = m(batch)
                    else:
                        p = np.full((len(batch), 1), 0.5)
                    flat_p = np.asarray(p, dtype=np.float32).reshape(-1)
                    preds_list.append(flat_p)
                    
                concatenated = np.concatenate(preds_list, axis=0) if preds_list else np.array([], dtype=np.float32)
                all_model_preds[name] = np.clip(concatenated, 0.0, 1.0)
            except Exception as pred_err:
                logger.error(f"Error predicting with model '{name}' on video frames: {pred_err}")
                all_model_preds[name] = np.full((analyzed_faces_count,), 0.5)

        # Distribute predictions back to frame records
        for i, rec_idx in enumerate(face_frame_indices):
            frame_probs: Dict[str, float] = {}
            for name in models.keys():
                frame_probs[name] = float(all_model_preds[name][i])
                
            frame_fused = fuse_probabilities(frame_probs, weights=weights, method=fusion_method)
            
            # Frame-level classification
            if frame_fused > fake_threshold:
                frame_class = "DEEPFAKE"
            elif frame_fused < real_threshold:
                frame_class = "REAL"
            else:
                frame_class = "UNCERTAIN"
                
            frame_records[rec_idx]["model_probabilities"] = frame_probs
            frame_records[rec_idx]["fused_probability"] = frame_fused
            frame_records[rec_idx]["frame_classification"] = frame_class

    # 5. Video-Level Aggregation
    agg_summary = aggregate_frame_predictions(frame_records, config)
    fused_video_prob = agg_summary["aggregated_probability"]

    # Calculate mean per-model probabilities for overall forensic report
    mean_model_probs: Dict[str, float] = {}
    for name in models.keys():
        scores = [
            rec["model_probabilities"][name]
            for rec in frame_records
            if rec.get("face_detected") and name in rec.get("model_probabilities", {})
        ]
        mean_model_probs[name] = float(np.mean(scores)) if scores else 0.0

    # 6. Uncertainty-Aware Forensic Decision Layer
    availability = inspect_configured_models(config)
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    verdict, reason, metrics = evaluate_forensic_uncertainty(
        fused_prob=fused_video_prob,
        model_probs=mean_model_probs,
        face_count=analyzed_faces_count,
        config=config
    )

    # 7. Honest Probability, Confidence & Ambiguity Scores
    scores = compute_verdict_scores(verdict, fused_video_prob, face_count=analyzed_faces_count)

    result = InferenceResult({
        "input_type": "video",
        "analysis_timestamp": timestamp_utc,
        "video_path": video_path,
        "model_availability": availability,
        "active_models": list(models.keys()),
        "ensemble_mode": len(models) >= 2,
        "video_metadata": {
            "fps": fps,
            "total_frames": total_frames,
            "duration_seconds": duration_sec,
            "sampled_frames": sampled_count,
            "analyzed_faces": analyzed_faces_count,
            "frame_skip": frame_skip,
        },
        "frame_predictions": frame_records,
        "aggregation": agg_summary,
        "model_probabilities": mean_model_probs,
        "fused_probability": fused_video_prob,
        "aggregated_visual_score": fused_video_prob if analyzed_faces_count > 0 else None,
        "prediction_probability": scores["prediction_probability"],
        "verdict": verdict,
        "confidence": float(scores["confidence"]),
        "ambiguity_score": float(scores["ambiguity_score"]),
        "uncertainty_score": float(scores["uncertainty_score"]),
        "score_label": scores["score_label"],
        "sampled_frames": sampled_count,
        "detected_faces": analyzed_faces_count,
        "reason": reason,
        "forensic_metrics": metrics,
        "limitations": PROTOTYPE_LIMITATIONS,
        "disclaimer": HONEST_SCOPE_DISCLAIMER
    })
    
    logger.info(
        f"Video Inference Complete for {video_path}: Verdict={verdict}, "
        f"VisualProb={fused_video_prob:.3f}, Ambiguity={scores['ambiguity_score']:.1f}%, "
        f"Analyzed Faces={analyzed_faces_count}"
    )
    return result

