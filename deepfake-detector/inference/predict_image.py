"""Deepfake prediction module for single images."""
import os
import logging
from typing import Any, Dict, Optional, Tuple, Union
import cv2
import numpy as np
import tensorflow as tf

from common.image_utils import load_image
from preprocessing.face_detector import FaceDetector
from preprocessing.face_cropper import crop_face
from preprocessing.image_resizer import resize_image
from datetime import datetime, timezone
from inference.utils import (
    load_ensemble_models,
    inspect_configured_models,
    compute_verdict_scores,
    fuse_probabilities,
    evaluate_forensic_uncertainty,
    HONEST_SCOPE_DISCLAIMER,
    PROTOTYPE_LIMITATIONS,
)

logger = logging.getLogger(__name__)


class InferenceResult(dict):
    """Custom dictionary result that also supports unpacking as (verdict, fused_probability)."""
    def __iter__(self):
        yield self.get("verdict", "UNCERTAIN / NEEDS REVIEW")
        yield self.get("fused_probability", 0.0)


def predict_single_image(
    image_input: Union[str, np.ndarray],
    model: Optional[Any] = None,
    config: Optional[Dict[str, Any]] = None
) -> InferenceResult:
    """Runs end-to-end deepfake inference on a single image.
    
    Workflow:
        1. Loads and validates image input (RGB).
        2. Detects human faces using MediaPipe (with OpenCV fallback).
        3. Crops the largest face with configured padding.
        4. Standardizes face crop to 224x224 and normalizes to [0, 1].
        5. Executes predictions on single model or loaded model ensemble.
        6. Fuses model probabilities.
        7. Evaluates uncertainty-aware forensic decision layer (REAL, DEEPFAKE, UNCERTAIN / NEEDS REVIEW).
    
    Args:
        image_input: Image file path string or RGB NumPy array.
        model: Optional single Keras model or dictionary of ensemble models.
               If None, automatically loads the ensemble configured in inference.yaml.
        config: System configuration dictionary.
        
    Returns:
        InferenceResult: Detailed dictionary containing:
            - 'input_type': 'image'
            - 'face_detected': bool
            - 'bounding_box': Optional[Tuple[int, int, int, int]]
            - 'model_probabilities': Dict[str, float]
            - 'fused_probability': float
            - 'verdict': 'REAL', 'DEEPFAKE', or 'UNCERTAIN / NEEDS REVIEW'
            - 'confidence': float (percentage 0.0 to 100.0)
            - 'reason': str (forensic explanation)
            - 'disclaimer': str
    """
    if config is None:
        from common.config import load_config
        config = load_config("config")
        
    inf_cfg = config.get("inference", {})
    vid_cfg = inf_cfg.get("video", {})
    fusion_cfg = inf_cfg.get("fusion", {})
    
    target_width = vid_cfg.get("target_width", 224)
    target_height = vid_cfg.get("target_height", 224)
    min_face_size = vid_cfg.get("min_face_size", 30)
    crop_padding = vid_cfg.get("crop_padding", 0.15)
    
    # 1. Load image
    if isinstance(image_input, str):
        logger.info(f"Loading image for inference: {image_input}")
        rgb_image = load_image(image_input)
    elif isinstance(image_input, np.ndarray):
        rgb_image = image_input
        if len(rgb_image.shape) == 2:  # Grayscale
            rgb_image = cv2.cvtColor(rgb_image, cv2.COLOR_GRAY2RGB)
    else:
        raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
    # 2. Resolve models
    models: Dict[str, tf.keras.Model] = {}
    if model is None:
        models = load_ensemble_models(config)
    elif isinstance(model, dict):
        models = model
    elif isinstance(model, tf.keras.Model):
        model_name = getattr(model, "name", "custom_model").lower()
        models[model_name] = model
    else:
        # Mock / generic callable
        models["model"] = model

    # 3. Detect Face
    face_box = None
    with FaceDetector(min_detection_confidence=0.5) as detector:
        face_box = detector.detect_largest_face(rgb_image, min_face_size=min_face_size)

    # 4. Handle No-Face Case
    availability = inspect_configured_models(config)
    timestamp_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")

    if face_box is None:
        logger.warning("No face detected in the provided image.")
        # Single image with no face -> UNCERTAIN / NEEDS REVIEW
        verdict, reason, metrics = evaluate_forensic_uncertainty(
            fused_prob=0.5,
            model_probs={},
            face_count=0,
            config=config
        )
        scores = compute_verdict_scores(verdict, 0.5, face_count=0)
        return InferenceResult({
            "input_type": "image",
            "analysis_timestamp": timestamp_utc,
            "face_detected": False,
            "bounding_box": None,
            "model_availability": availability,
            "active_models": list(models.keys()),
            "ensemble_mode": len(models) >= 2,
            "model_probabilities": {},
            "fused_probability": 0.5,
            "aggregated_visual_score": None,
            "prediction_probability": scores["prediction_probability"],
            "verdict": verdict,
            "confidence": scores["confidence"],
            "ambiguity_score": scores["ambiguity_score"],
            "uncertainty_score": scores["uncertainty_score"],
            "score_label": scores["score_label"],
            "sampled_frames": 1,
            "detected_faces": 0,
            "reason": reason,
            "forensic_metrics": metrics,
            "limitations": PROTOTYPE_LIMITATIONS,
            "disclaimer": HONEST_SCOPE_DISCLAIMER
        })

    # 5. Crop and Preprocess Face
    face_crop = crop_face(rgb_image, face_box, padding=crop_padding)
    face_resized = resize_image(face_crop, target_width=target_width, target_height=target_height)
    face_norm = face_resized.astype(np.float32) / 255.0
    input_tensor = np.expand_dims(face_norm, axis=0)

    # 6. Predict with Models
    model_probs: Dict[str, float] = {}
    for name, m in models.items():
        try:
            if hasattr(m, "predict"):
                pred = m.predict(input_tensor, verbose=0)
                prob = float(np.asarray(pred).reshape(-1)[0])
            elif callable(m):
                pred = m(input_tensor)
                prob = float(np.asarray(pred).reshape(-1)[0])
            else:
                prob = 0.5
            model_probs[name] = float(np.clip(prob, 0.0, 1.0))
        except Exception as e:
            logger.error(f"Error predicting with model '{name}': {e}")
            model_probs[name] = 0.5

    # 7. Fuse Probabilities
    fusion_method = fusion_cfg.get("method", "weighted_average")
    weights = fusion_cfg.get("weights", None)
    fused_prob = fuse_probabilities(model_probs, weights=weights, method=fusion_method)

    # 8. Evaluate Forensic Uncertainty (For single image, minimum required faces is 1)
    single_img_config = dict(config)
    if "inference" in single_img_config and "uncertainty" in single_img_config["inference"]:
        single_img_config["inference"] = dict(single_img_config["inference"])
        single_img_config["inference"]["uncertainty"] = dict(single_img_config["inference"]["uncertainty"])
        single_img_config["inference"]["uncertainty"]["min_analyzed_faces"] = 1
        
    verdict, reason, metrics = evaluate_forensic_uncertainty(
        fused_prob=fused_prob,
        model_probs=model_probs,
        face_count=1,
        config=single_img_config
    )

    scores = compute_verdict_scores(verdict, fused_prob, face_count=1)

    result = InferenceResult({
        "input_type": "image",
        "analysis_timestamp": timestamp_utc,
        "face_detected": True,
        "bounding_box": face_box,
        "model_availability": availability,
        "active_models": list(models.keys()),
        "ensemble_mode": len(models) >= 2,
        "model_probabilities": model_probs,
        "fused_probability": fused_prob,
        "aggregated_visual_score": fused_prob,
        "prediction_probability": scores["prediction_probability"],
        "verdict": verdict,
        "confidence": float(scores["confidence"]),
        "ambiguity_score": float(scores["ambiguity_score"]),
        "uncertainty_score": float(scores["uncertainty_score"]),
        "score_label": scores["score_label"],
        "sampled_frames": 1,
        "detected_faces": 1,
        "reason": reason,
        "forensic_metrics": metrics,
        "limitations": PROTOTYPE_LIMITATIONS,
        "disclaimer": HONEST_SCOPE_DISCLAIMER
    })
    
    logger.info(
        f"Image Inference Complete: Verdict={verdict}, Prob={fused_prob:.3f}, "
        f"ScoreLabel={scores['score_label']} ({scores['ambiguity_score']:.1f}% ambiguity)"
    )
    return result

