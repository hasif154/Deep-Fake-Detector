"""Utilities for model inference, checkpoint availability checks, probability fusion, and uncertainty-aware forensic evaluation."""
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

PROTOTYPE_LIMITATIONS = [
    "Visual facial-frame analysis only (no audio, lip-sync, or cross-modal attention signals are evaluated).",
    "Frame-level scores indicate visual anomaly likelihood, not confirmed pixel-level manipulation localization.",
    "Active MobileNetV2 checkpoint (outputs/models/best_model.keras) is a baseline smoke-run model and is not calibrated for production forensic accuracy.",
]


def _resolve_model_path(path_value: Optional[str], project_root: str) -> Optional[str]:
    """Resolves a configured model path relative to project_root."""
    if not path_value or not isinstance(path_value, str):
        return None
    if os.path.isabs(path_value):
        return os.path.normpath(path_value)
    return os.path.normpath(os.path.join(project_root, path_value))


def inspect_configured_models(
    config: Dict[str, Any],
    project_root: Optional[str] = None,
) -> Dict[str, Dict[str, Any]]:
    """Inspects configured model checkpoints on disk without loading weights into memory."""
    if project_root is None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    inf_cfg = config.get("inference", {})
    models_cfg = inf_cfg.get("models", {})

    specs = [
        ("mobilenetv2", models_cfg.get("mobilenetv2_path", "outputs/models/best_model.keras")),
        ("efficientnetb0", models_cfg.get("efficientnetb0_path", None)),
    ]

    availability: Dict[str, Dict[str, Any]] = {}
    for name, raw_path in specs:
        resolved = _resolve_model_path(raw_path, project_root)
        exists = bool(resolved and os.path.isfile(resolved))
        if not raw_path:
            status = "not_configured"
        elif exists:
            status = "trained_checkpoint_available"
        else:
            status = "checkpoint_missing"

        availability[name] = {
            "configured_path": raw_path,
            "resolved_path": resolved,
            "available": exists,
            "trained": exists,
            "enabled": exists,
            "status": status,
        }
    return availability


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
    """Loads only trained model checkpoints configured in inference.yaml.
    
    Untrained backbones (e.g., ImageNet backbone with random classification head)
    are intentionally excluded unless explicitly enabled via allow_untrained_fallback.
    
    Args:
        config: System configuration dictionary.
        project_root: Root directory of the deepfake-detector repository.
        
    Returns:
        Dict[str, tf.keras.Model]: Mapping of model name to loaded Keras model instance.
    """
    models: Dict[str, tf.keras.Model] = {}

    if project_root is None:
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

    inf_cfg = config.get("inference", {})
    models_cfg = inf_cfg.get("models", {})
    allow_untrained = bool(models_cfg.get("allow_untrained_fallback", False))

    availability = inspect_configured_models(config, project_root=project_root)

    for name in ("mobilenetv2", "efficientnetb0"):
        info = availability[name]
        if info["available"] and info["resolved_path"]:
            try:
                models[name] = load_prediction_model(info["resolved_path"])
            except Exception as e:
                logger.warning(f"Could not load trained {name} checkpoint from {info['resolved_path']}: {e}")
        else:
            logger.info(
                f"Skipping {name}: no trained checkpoint available (status={info['status']})."
            )

    if not models and allow_untrained:
        logger.warning("No trained checkpoints found; allow_untrained_fallback=True, building MobileNetV2 fallback.")
        from training.models.mobilenet import MobileNetV2Builder
        models["mobilenetv2"] = MobileNetV2Builder(config).build()

    if not models:
        raise RuntimeError(
            "No trained model checkpoints are available for inference. "
            "Ensure at least one valid .keras checkpoint exists in config/inference.yaml."
        )

    if len(models) == 1:
        logger.info(f"Running single-model visual inference using: {list(models.keys())[0]}")
    else:
        logger.info(f"Loaded ensemble models: {list(models.keys())}")
    return models


def fuse_probabilities(
    model_probs: Dict[str, float],
    weights: Optional[Dict[str, float]] = None,
    method: str = "weighted_average"
) -> float:
    """Fuses prediction probabilities from one or more models.
    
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
        return float(np.clip(list(model_probs.values())[0], 0.0, 1.0))
        
    if method == "max":
        return float(np.clip(max(model_probs.values()), 0.0, 1.0))
        
    if method in ("weighted_average", "average"):
        if weights is None or method == "average":
            return float(np.clip(np.mean(list(model_probs.values())), 0.0, 1.0))
            
        total_weight = 0.0
        weighted_sum = 0.0
        for name, prob in model_probs.items():
            w = weights.get(name, 1.0)
            weighted_sum += prob * w
            total_weight += w
            
        if total_weight > 0:
            return float(np.clip(weighted_sum / total_weight, 0.0, 1.0))
        return float(np.clip(np.mean(list(model_probs.values())), 0.0, 1.0))
        
    # Default fallback
    return float(np.clip(np.mean(list(model_probs.values())), 0.0, 1.0))


def compute_verdict_scores(
    verdict: str,
    fused_prob: float,
    face_count: int,
) -> Dict[str, Any]:
    """Computes separate prediction probability, confidence, and ambiguity/uncertainty metrics.
    
    Avoids reporting an ambiguous ~0.5 score as high prediction confidence.
    """
    prob = float(np.clip(fused_prob, 0.0, 1.0))
    # Ambiguity peaks at 100% when prob == 0.50 and drops to 0% at prob 0.0 or 1.0
    ambiguity_score = float(np.clip((1.0 - 2.0 * abs(prob - 0.5)) * 100.0, 0.0, 100.0))

    if face_count == 0:
        return {
            "prediction_probability": None,
            "confidence": 0.0,
            "ambiguity_score": 100.0,
            "uncertainty_score": 100.0,
            "score_label": "No Facial Evidence",
        }

    if verdict == "REAL":
        return {
            "prediction_probability": prob,
            "confidence": float((1.0 - prob) * 100.0),
            "ambiguity_score": ambiguity_score,
            "uncertainty_score": ambiguity_score,
            "score_label": "Authenticity Confidence",
        }

    if verdict == "DEEPFAKE":
        return {
            "prediction_probability": prob,
            "confidence": float(prob * 100.0),
            "ambiguity_score": ambiguity_score,
            "uncertainty_score": ambiguity_score,
            "score_label": "Manipulation Confidence",
        }

    # UNCERTAIN / NEEDS REVIEW: confidence reflects decisiveness away from 0.5 (low for ~0.5),
    # while ambiguity_score / uncertainty_score reflects how close the score is to the 0.5 boundary.
    decisiveness = float(np.clip(abs(prob - 0.5) * 200.0, 0.0, 100.0))
    return {
        "prediction_probability": prob,
        "confidence": decisiveness,
        "ambiguity_score": ambiguity_score,
        "uncertainty_score": ambiguity_score,
        "score_label": "Ambiguity / Uncertainty",
    }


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
    """Uncertainty-aware forensic decision layer.
    
    Evaluates confidence margins, inter-model disagreement (when multiple models are active),
    and facial density to return: 'REAL', 'DEEPFAKE', or 'UNCERTAIN / NEEDS REVIEW'.
    """
    inf_cfg = config.get("inference", {})
    unc_cfg = inf_cfg.get("uncertainty", {})
    
    real_threshold = float(unc_cfg.get("real_threshold", 0.35))
    fake_threshold = float(unc_cfg.get("fake_threshold", 0.65))
    disagreement_threshold = float(unc_cfg.get("disagreement_threshold", 0.30))
    min_faces = int(unc_cfg.get("min_analyzed_faces", 3))
    
    # Calculate inter-model disagreement only when 2+ models are active
    disagreement = 0.0
    if len(model_probs) >= 2:
        probs = list(model_probs.values())
        disagreement = float(max(probs) - min(probs))

    active_models = list(model_probs.keys())
    ensemble_mode = len(active_models) >= 2
    model_mode_note = (
        f"Active ensemble: {', '.join(active_models)}."
        if ensemble_mode
        else (f"Single-model visual mode ({active_models[0]})." if active_models else "No active model predictions.")
    )
    ambiguity_score = float(np.clip((1.0 - 2.0 * abs(float(fused_prob) - 0.5)) * 100.0, 0.0, 100.0))

    metrics = {
        "fused_probability": float(fused_prob),
        "model_probabilities": model_probs,
        "active_models": active_models,
        "ensemble_mode": ensemble_mode,
        "model_disagreement": disagreement,
        "disagreement_threshold": disagreement_threshold,
        "real_threshold": real_threshold,
        "fake_threshold": fake_threshold,
        "face_count": face_count,
        "min_analyzed_faces": min_faces,
        "ambiguity_score": ambiguity_score,
        "uncertainty_score": ambiguity_score,
        "disclaimer": HONEST_SCOPE_DISCLAIMER,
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
            f"(minimum required: {min_faces}). {model_mode_note}"
        )
        return verdict, reason, metrics
        
    # Rule 3: High model disagreement (multi-model only)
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
            f"Facial morphology consistent with authentic media ({confidence:.1f}% authenticity confidence). "
            f"{model_mode_note}"
        )
        return verdict, reason, metrics
        
    # Rule 5: Clear DEEPFAKE verdict
    if fused_prob > fake_threshold:
        verdict = "DEEPFAKE"
        confidence = fused_prob * 100
        reason = (
            f"High deepfake probability ({fused_prob:.3f} > {fake_threshold:.2f}). "
            f"Detected visual anomalies indicative of digital facial manipulation ({confidence:.1f}% manipulation confidence). "
            f"{model_mode_note}"
        )
        return verdict, reason, metrics
        
    # Rule 6: Marginal uncertainty (ambiguous band)
    verdict = "UNCERTAIN / NEEDS REVIEW"
    reason = (
        f"Marginal score: Visual probability {fused_prob:.3f} lies in the ambiguous "
        f"range [{real_threshold:.2f}, {fake_threshold:.2f}] (ambiguity {ambiguity_score:.1f}%). "
        f"Manual inspection recommended. {model_mode_note}"
    )
    return verdict, reason, metrics
