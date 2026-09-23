"""Inference package for hybrid deepfake detection."""
from inference.utils import (
    load_prediction_model,
    load_ensemble_models,
    fuse_probabilities,
    aggregate_frame_predictions,
    evaluate_forensic_uncertainty,
    HONEST_SCOPE_DISCLAIMER,
)
from inference.predict_image import predict_single_image, InferenceResult
from inference.predict_video import predict_video_deepfake

__all__ = [
    "predict_single_image",
    "predict_video_deepfake",
    "load_prediction_model",
    "load_ensemble_models",
    "fuse_probabilities",
    "aggregate_frame_predictions",
    "evaluate_forensic_uncertainty",
    "HONEST_SCOPE_DISCLAIMER",
    "InferenceResult",
]
