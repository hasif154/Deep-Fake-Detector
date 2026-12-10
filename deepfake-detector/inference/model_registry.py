"""Thread-safe model registry managing visual and audio checkpoints independently."""
import csv
import logging
import os
import threading
from typing import Any, Dict, Optional

import tensorflow as tf

from inference.utils import _resolve_model_path, load_prediction_model

logger = logging.getLogger(__name__)

DISABLED_CHECKPOINT_MESSAGE = "Model checkpoint unavailable — inference disabled."
MULTIMODAL_SCHEDULE_MESSAGE = (
    "Cross-modal attention and multimodal fusion are scheduled for Milestone 3."
)


def _count_csv_epochs(csv_path: str) -> Optional[int]:
    """Returns the number of logged epochs in a training_history.csv file, or None."""
    if not csv_path or not os.path.isfile(csv_path):
        return None
    try:
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = [row for row in reader if row]
        return len(rows)
    except Exception as exc:
        logger.debug("Could not inspect training history at %s: %s", csv_path, exc)
        return None


def _file_size_mb(path: Optional[str]) -> Optional[float]:
    """Returns file size in megabytes rounded to 2 decimal places, or None."""
    if not path or not os.path.isfile(path):
        return None
    try:
        return round(os.path.getsize(path) / (1024.0 * 1024.0), 2)
    except OSError:
        return None


class ModelRegistry:
    """Manages independent visual (MobileNetV2) and audio (EfficientNetB0) checkpoints.

    Never instantiates or loads untrained models. Checkpoints are loaded lazily
    and thread-safely on demand when their file exists on disk.
    """

    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        project_root: Optional[str] = None,
    ) -> None:
        self.config: Dict[str, Any] = config or {}
        self.project_root: str = (
            os.path.abspath(project_root)
            if project_root
            else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        )
        self._visual_lock = threading.Lock()
        self._audio_lock = threading.Lock()
        self._visual_model: Optional[tf.keras.Model] = None
        self._audio_model: Optional[tf.keras.Model] = None
        self._visual_load_error: Optional[str] = None
        self._audio_load_error: Optional[str] = None

    def _get_inference_cfg(self) -> Dict[str, Any]:
        return self.config.get("inference", {}) if isinstance(self.config, dict) else {}

    def _resolve_branch_path(self, key: str, default: Optional[str] = None) -> tuple[Optional[str], Optional[str]]:
        models_cfg = self._get_inference_cfg().get("models", {})
        raw_path = models_cfg.get(key, default)
        resolved = _resolve_model_path(raw_path, self.project_root)
        return raw_path, resolved

    def _detect_visual_smoke_note(self, resolved_path: Optional[str], available: bool) -> Optional[str]:
        if not available:
            return None
        candidate_csvs = []
        if resolved_path:
            ckpt_dir = os.path.dirname(resolved_path)
            candidate_csvs.append(os.path.join(ckpt_dir, "training_history.csv"))
            candidate_csvs.append(os.path.join(os.path.dirname(ckpt_dir), "logs", "training_history.csv"))
        candidate_csvs.append(os.path.join(self.project_root, "outputs", "logs", "training_history.csv"))

        for csv_path in candidate_csvs:
            epochs = _count_csv_epochs(csv_path)
            if epochs is not None:
                if epochs <= 1:
                    return (
                        f"1-epoch baseline smoke checkpoint ({epochs} epoch logged in "
                        f"training_history.csv; not calibrated for production forensic accuracy)."
                    )
                return f"Trained checkpoint ({epochs} epochs logged)."
        return None

    def get_visual_model(self) -> Optional[tf.keras.Model]:
        """Thread-safely lazy-loads and returns the trained visual MobileNetV2 model, or None."""
        _, resolved = self._resolve_branch_path("mobilenetv2_path", "outputs/models/best_model.keras")
        if not resolved or not os.path.isfile(resolved):
            return None

        if self._visual_model is not None:
            return self._visual_model

        with self._visual_lock:
            if self._visual_model is not None:
                return self._visual_model
            try:
                self._visual_model = load_prediction_model(resolved)
                self._visual_load_error = None
            except Exception as exc:
                self._visual_load_error = str(exc)
                logger.warning("Failed to load visual model from %s: %s", resolved, exc)
                return None
        return self._visual_model

    def get_audio_model(self) -> Optional[tf.keras.Model]:
        """Thread-safely lazy-loads and returns the trained audio EfficientNetB0 model, or None."""
        _, resolved = self._resolve_branch_path("efficientnetb0_path", None)
        if not resolved or not os.path.isfile(resolved):
            return None

        if self._audio_model is not None:
            return self._audio_model

        with self._audio_lock:
            if self._audio_model is not None:
                return self._audio_model
            try:
                self._audio_model = load_prediction_model(resolved)
                self._audio_load_error = None
            except Exception as exc:
                self._audio_load_error = str(exc)
                logger.warning("Failed to load audio model from %s: %s", resolved, exc)
                return None
        return self._audio_model

    def get_status(self) -> Dict[str, Any]:
        """Returns independent availability and runtime status for visual, audio, and multimodal branches."""
        v_raw, v_resolved = self._resolve_branch_path(
            "mobilenetv2_path", "outputs/models/best_model.keras"
        )
        v_exists = bool(v_resolved and os.path.isfile(v_resolved))
        v_loaded = self._visual_model is not None
        v_status = (
            "trained_checkpoint_available"
            if v_exists
            else ("not_configured" if not v_raw else "checkpoint_missing")
        )
        v_note = self._detect_visual_smoke_note(v_resolved, v_exists)
        v_message = (
            "Trained visual checkpoint available."
            if v_exists
            else DISABLED_CHECKPOINT_MESSAGE
        )
        if self._visual_load_error:
            v_message = f"Checkpoint load error: {self._visual_load_error}"

        visual_info: Dict[str, Any] = {
            "model_name": "mobilenetv2",
            "backbone": "MobileNetV2",
            "modality": "visual",
            "available": v_exists,
            "trained": v_exists,
            "loaded": v_loaded,
            "status": v_status,
            "checkpoint_path": v_raw,
            "resolved_path": v_resolved,
            "size_mb": _file_size_mb(v_resolved),
            "note": v_note,
            "message": v_message,
        }

        a_raw, a_resolved = self._resolve_branch_path("efficientnetb0_path", None)
        a_exists = bool(a_resolved and os.path.isfile(a_resolved))
        a_loaded = self._audio_model is not None
        a_status = (
            "trained_checkpoint_available"
            if a_exists
            else ("not_configured" if not a_raw else "checkpoint_missing")
        )
        a_message = (
            "Trained audio checkpoint available."
            if a_exists
            else DISABLED_CHECKPOINT_MESSAGE
        )
        if self._audio_load_error:
            a_message = f"Checkpoint load error: {self._audio_load_error}"

        audio_info: Dict[str, Any] = {
            "model_name": "efficientnetb0",
            "backbone": "EfficientNetB0",
            "modality": "audio",
            "available": a_exists,
            "trained": a_exists,
            "loaded": a_loaded,
            "status": a_status,
            "checkpoint_path": a_raw,
            "resolved_path": a_resolved,
            "size_mb": _file_size_mb(a_resolved),
            "note": None if a_exists else DISABLED_CHECKPOINT_MESSAGE,
            "message": a_message,
        }

        mm_cfg = self._get_inference_cfg().get("multimodal", {})
        multimodal_info: Dict[str, Any] = {
            "enabled": bool(mm_cfg.get("enabled", False)),
            "scheduled_milestone": str(mm_cfg.get("scheduled_milestone", "Milestone 3")),
            "message": str(mm_cfg.get("message", MULTIMODAL_SCHEDULE_MESSAGE)),
        }

        return {
            "visual": visual_info,
            "audio": audio_info,
            "multimodal": multimodal_info,
            "models": {
                "mobilenetv2": visual_info,
                "efficientnetb0": audio_info,
            },
        }
