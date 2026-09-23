"""Utilities for model inference, ensemble loading, probability fusion, and uncertainty-aware forensic evaluation."""
import os
import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import tensorflow as tf

logger = logging.getLogger(__name__)

HONEST_SCOPE_DISCLAIMER = (
    "Forensic assessment is based on transfer learning classifiers trained on facial "
    "manipulation artifacts. It cannot guarantee detection of novel, unseen generative AI "
    "architectures, non-facial tampering, or low-resolution compression degradation."
)


def load_prediction_model(model_path: str) -> tf.keras.Model:
    """Loads a compiled or saved Keras model from disk for inference.
    
    Args:
        model_path: Path to the saved Keras model file (.keras or .h5).
        
    Returns:
        tf.keras.Model: Loaded Keras model instance.
        
    Raises:
        FileNotFoundError: If model_path does not exist.
        ValueError: If model cannot be loaded.
    """
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found at: {model_path}")
        
    try:
        logger.info(f"Loading prediction model from {model_path}...")
        model = tf.keras.models.load_model(model_path, compile=False)
        logger.info(f"Model '{model.name}' loaded successfully ({model.count_params():,} parameters).")
        return model
    except Exception as e:
        logger.error(f"Failed to load Keras model from {model_path}: {e}")
        raise ValueError(f"Could not load model from {model_path}: {e}") from e


def load_ensemble_models(
    config: Dict[str, Any],
    project_root: Optional[str] = None
) -> Dict[str, tf.keras.Model]:
    """Loads or instantiates the MobileNetV2 and EfficientNetB0 models for ensemble inference.
    
    Args:
        config: System configuration dictionary.
        project_root: Root directory of the deepfake-detector repository.
        
    Returns:
        Dict[str, tf.keras.Model]: Mapping of model name to Keras model instance.
    """
    models: Dict[str, tf.keras.Model] = {}
    
    if project_root is None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        
    inf_cfg = config.get("inference", {})
    models_cfg = inf_cfg.get("models", {})
    
    # 1. Resolve MobileNetV2
    mobilenet_path = models_cfg.get("mobilenetv2_path", "outputs/models/best_model.keras")
    if mobilenet_path:
        full_mobilenet_path = (
            mobilenet_path if os.path.isabs(mobilenet_path)
            else os.path.normpath(os.path.join(project_root, mobilenet_path))
        )
        if os.path.exists(full_mobilenet_path):
            try:
                models["mobilenetv2"] = load_prediction_model(full_mobilenet_path)
            except Exception as e:
                logger.warning(f"Could not load saved MobileNetV2 from {full_mobilenet_path}: {e}")
                
    if "mobilenetv2" not in models:
        try:
            logger.info("Initializing MobileNetV2 architecture with pretrained ImageNet weights...")
            from training.models.mobilenet import MobileNetV2Builder
            models["mobilenetv2"] = MobileNetV2Builder(config).build()
        except Exception as e:
            logger.warning(f"Could not build MobileNetV2: {e}")

    # 2. Resolve EfficientNetB0
    effnet_path = models_cfg.get("efficientnetb0_path", None)
    if effnet_path:
        full_effnet_path = (
            effnet_path if os.path.isabs(effnet_path)
            else os.path.normpath(os.path.join(project_root, effnet_path))
        )
        if os.path.exists(full_effnet_path):
            try:
                models["efficientnetb0"] = load_prediction_model(full_effnet_path)
            except Exception as e:
                logger.warning(f"Could not load saved EfficientNetB0 from {full_effnet_path}: {e}")

    if "efficientnetb0" not in models:
        try:
            logger.info("Initializing EfficientNetB0 architecture with pretrained ImageNet weights...")
            from training.models.efficientnet import EfficientNetBuilder
            models["efficientnetb0"] = EfficientNetBuilder(config).build()
        except Exception as e:
            logger.warning(f"Could not build EfficientNetB0: {e}")

    if not models:
        raise RuntimeError("No models could be loaded or initialized for inference.")
        
    logger.info(f"Loaded ensemble models: {list(models.keys())}")
    return models


def fuse_probabilities(
    model_probs: Dict[str, float],
    weights: Optional[Dict[str, float]] = None,
    method: str = "weighted_average"
) -> float:
    """Fuses prediction probabilities from multiple models.
    
    Args:
        model_probs: Mapping of model name to predicted probability (0.0 to 1.0).
        weights: Optional dictionary of weights for each model name.
        method: Fusion strategy ('weighted_average', 'average', or 'max').
        
    Returns:
        float: Fused probability score between 0.0 and 1.0.
    """
    if not model_probs:
        return 0.5
        
    if len(model_probs) == 1:
        return float(list(model_probs.values())[0])
        
    if method == "max":
        return float(max(model_probs.values()))
        
    if method in ("weighted_average", "average"):
        if weights is None or method == "average":
            return float(np.mean(list(model_probs.values())))
            
        total_weight = 0.0
        weighted_sum = 0.0
        for name, prob in model_probs.items():
            w = weights.get(name, 1.0)
            weighted_sum += prob * w
            total_weight += w
            
        if total_weight > 0:
            return float(np.clip(weighted_sum / total_weight, 0.0, 1.0))
        return float(np.mean(list(model_probs.values())))
        
    # Default fallback
    return float(np.mean(list(model_probs.values())))


def aggregate_frame_predictions(
    frame_records: List[Dict[str, Any]],
    config: Dict[str, Any]
) -> Dict[str, Any]:
    """Aggregates frame-level deepfake predictions into a video-level score.
    
    Args:
        frame_records: List of frame prediction dictionaries.
        config: System configuration dictionary.
        
    Returns:
        Dict[str, Any]: Aggregation summary dictionary.
    """
    inf_cfg = config.get("inference", {})
    agg_cfg = inf_cfg.get("aggregation", {})
    method = agg_cfg.get("method", "top_k_suspicious")
    top_k_ratio = float(agg_cfg.get("top_k_ratio", 0.25))
    
    valid_fused_probs = [
        rec["fused_probability"] for rec in frame_records
        if rec.get("face_detected", False) and rec.get("fused_probability") is not None
    ]
    
    analyzed_faces = len(valid_fused_probs)
    if analyzed_faces == 0:
        return {
            "mean_fused_probability": 0.0,
            "max_fused_probability": 0.0,
            "aggregated_probability": 0.0,
            "analyzed_faces": 0,
            "aggregation_method": method,
            "top_k_count": 0,
        }
        
    mean_prob = float(np.mean(valid_fused_probs))
    max_prob = float(np.max(valid_fused_probs))
    
    if method == "max":
        aggregated_prob = max_prob
        top_k_count = 1
    elif method == "top_k_suspicious":
        sorted_probs = sorted(valid_fused_probs, reverse=True)
        top_k_count = max(1, int(np.ceil(analyzed_faces * top_k_ratio)))
        aggregated_prob = float(np.mean(sorted_probs[:top_k_count]))
    else:  # 'mean'
        aggregated_prob = mean_prob
        top_k_count = analyzed_faces
        
    return {
        "mean_fused_probability": mean_prob,
        "max_fused_probability": max_prob,
        "aggregated_probability": aggregated_prob,
        "analyzed_faces": analyzed_faces,
        "aggregation_method": method,
        "top_k_count": top_k_count,
    }


def evaluate_forensic_uncertainty(
    fused_prob: float,
    model_probs: Dict[str, float],
    face_count: int,
    config: Dict[str, Any]
) -> Tuple[str, str, Dict[str, Any]]:
    """Phase 6: Uncertainty-aware forensic decision layer.
    
    Evaluates confidence margins, inter-model disagreement, and facial density
    to return a definitive verdict: 'REAL', 'DEEPFAKE', or 'UNCERTAIN / NEEDS REVIEW'.
    
    Args:
        fused_prob: Fused prediction probability (0.0 to 1.0).
        model_probs: Per-model prediction probabilities dictionary.
        face_count: Number of valid analyzed face frames.
        config: System configuration dictionary.
        
    Returns:
        Tuple[str, str, Dict[str, Any]]:
            - verdict: 'REAL', 'DEEPFAKE', or 'UNCERTAIN / NEEDS REVIEW'
            - reason: Human-readable forensic explanation
            - metrics: Diagnostic metrics (disagreement, thresholds, margins)
    """
    inf_cfg = config.get("inference", {})
    unc_cfg = inf_cfg.get("uncertainty", {})
    
    real_threshold = float(unc_cfg.get("real_threshold", 0.35))
    fake_threshold = float(unc_cfg.get("fake_threshold", 0.65))
    disagreement_threshold = float(unc_cfg.get("disagreement_threshold", 0.30))
    min_faces = int(unc_cfg.get("min_analyzed_faces", 3))
    
    # Calculate inter-model disagreement
    disagreement = 0.0
    if len(model_probs) >= 2:
        probs = list(model_probs.values())
        disagreement = float(abs(probs[0] - probs[1]))
        
    metrics = {
        "fused_probability": float(fused_prob),
        "model_probabilities": model_probs,
        "model_disagreement": disagreement,
        "disagreement_threshold": disagreement_threshold,
        "real_threshold": real_threshold,
        "fake_threshold": fake_threshold,
        "face_count": face_count,
        "min_analyzed_faces": min_faces,
        "disclaimer": HONEST_SCOPE_DISCLAIMER
    }
    
    # Rule 1: No faces detected
    if face_count == 0:
        verdict = "UNCERTAIN / NEEDS REVIEW"
        reason = "No human faces detected in the media to assess manipulation."
        return verdict, reason, metrics
        
    # Rule 2: Insufficient face density
    if face_count < min_faces:
        verdict = "UNCERTAIN / NEEDS REVIEW"
        reason = (
            f"Insufficient facial evidence: only {face_count} face frame(s) detected "
            f"(minimum required: {min_faces})."
        )
        return verdict, reason, metrics
        
    # Rule 3: High model disagreement
    if len(model_probs) >= 2 and disagreement > disagreement_threshold:
        model_names = list(model_probs.keys())
        verdict = "UNCERTAIN / NEEDS REVIEW"
        reason = (
            f"High model conflict: {model_names[0]} ({model_probs[model_names[0]]:.3f}) and "
            f"{model_names[1]} ({model_probs[model_names[1]]:.3f}) diverge by "
            f"{disagreement:.3f} > threshold {disagreement_threshold:.2f}."
        )
        return verdict, reason, metrics
        
    # Rule 4: Clear REAL verdict
    if fused_prob < real_threshold:
        verdict = "REAL"
        confidence = (1.0 - fused_prob) * 100
        reason = (
            f"Low deepfake probability ({fused_prob:.3f} < {real_threshold:.2f}). "
            f"Facial morphology consistent with authentic media ({confidence:.1f}% confidence)."
        )
        return verdict, reason, metrics
        
    # Rule 5: Clear DEEPFAKE verdict
    if fused_prob > fake_threshold:
        verdict = "DEEPFAKE"
        confidence = fused_prob * 100
        reason = (
            f"High deepfake probability ({fused_prob:.3f} > {fake_threshold:.2f}). "
            f"Detected visual anomalies indicative of digital facial manipulation ({confidence:.1f}% confidence)."
        )
        return verdict, reason, metrics
        
    # Rule 6: Marginal uncertainty (ambiguous band)
    verdict = "UNCERTAIN / NEEDS REVIEW"
    reason = (
        f"Marginal score: Fused probability {fused_prob:.3f} lies in the ambiguous "
        f"range [{real_threshold:.2f}, {fake_threshold:.2f}]. Manual inspection recommended."
    )
    return verdict, reason, metrics

