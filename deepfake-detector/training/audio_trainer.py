"""Audio branch training orchestrator for EfficientNetB0_Audio."""
import copy
import json
import logging
import os
import random
import time
from typing import Any, Dict, List, Optional

import numpy as np
import tensorflow as tf

from common.exceptions import DatasetError
from training.branch_evaluator import evaluate_branch_checkpoint
from training.callbacks import get_callbacks
from training.manifest_dataset import load_audio_manifest_datasets
from training.models.audio_efficientnet import AudioEfficientNetBuilder

logger = logging.getLogger(__name__)


def _merge_history(
    existing: Dict[str, List[float]],
    new_history: Dict[str, List[float]],
) -> Dict[str, List[float]]:
    """Appends resumed epoch metrics onto existing history lists."""
    merged = {key: [float(v) for v in vals] for key, vals in existing.items()}
    for key, vals in new_history.items():
        cast_vals = [float(v) for v in vals]
        if key in merged:
            merged[key].extend(cast_vals)
        else:
            merged[key] = cast_vals
    return merged


def train_audio_model(
    config: Dict[str, Any],
    manifest_csv: str,
    alignment_csv: Optional[str] = None,
    output_dir: Optional[str] = None,
    dataset_name: str = "asvspoof",
    dataset_version: str = "1.0",
) -> Dict[str, Any]:
    """Trains or resumes ``EfficientNetB0_Audio`` on manifest-defined audio spectrograms.

    Loads audio datasets via ``load_audio_manifest_datasets``, builds or resumes
    ``AudioEfficientNetBuilder``, trains with balanced ``class_weight`` and standard
    Keras callbacks, persists ``final_model.keras`` and ``training_history.json``,
    and evaluates the resulting checkpoint on the held-out test split via
    ``evaluate_branch_checkpoint``.

    Args:
        config: Combined system configuration dictionary.
        manifest_csv: Path to the audio/master dataset manifest CSV.
        alignment_csv: Optional path to ``alignment_metadata.csv`` containing
            precomputed ``.npy`` spectrogram paths.
        output_dir: Optional output directory overriding ``config['paths']['outputs_root']``.
        dataset_name: Dataset identifier stored in evaluation metadata.
        dataset_version: Dataset version string stored in evaluation metadata.

    Returns:
        Dict[str, Any]: Summary containing paths, training history, metadata, and
            test-set evaluation metrics.

    Raises:
        DatasetError: If ``resume=True`` is configured without an existing checkpoint.
    """
    logger.info("Initializing audio deepfake training workflow...")
    effective_config = copy.deepcopy(config) if isinstance(config, dict) else {}

    random_seed = int(effective_config.get("random_seed", 42))
    random.seed(random_seed)
    np.random.seed(random_seed)
    tf.random.set_seed(random_seed)
    logger.info("Reproducibility random seed set to: %d", random_seed)

    paths_cfg = effective_config.setdefault("paths", {})
    if output_dir is not None:
        outputs_root = os.path.abspath(output_dir)
        paths_cfg["outputs_root"] = outputs_root
    else:
        outputs_root = os.path.abspath(paths_cfg.get("outputs_root", "outputs"))
        paths_cfg["outputs_root"] = outputs_root

    checkpoint_dir = os.path.join(outputs_root, "checkpointer")
    log_dir = os.path.join(outputs_root, "logs")
    eval_dir = os.path.join(outputs_root, "evaluation")
    os.makedirs(checkpoint_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    train_ds, val_ds, test_ds, metadata_summary = load_audio_manifest_datasets(
        manifest_csv=manifest_csv,
        alignment_csv=alignment_csv,
        config=effective_config,
    )

    train_cfg = effective_config.setdefault("training", {})
    resume = bool(train_cfg.get("resume", False))
    initial_epoch = 0

    if resume:
        latest_ckpt_path = os.path.join(checkpoint_dir, "latest_checkpoint.keras")
        info_path = os.path.join(checkpoint_dir, "checkpoint_info.json")
        if os.path.exists(latest_ckpt_path) and os.path.exists(info_path):
            logger.info("Resuming audio training from checkpoint: %s", latest_ckpt_path)
            try:
                model = tf.keras.models.load_model(latest_ckpt_path)
                with open(info_path, "r", encoding="utf-8") as f:
                    info = json.load(f)
                initial_epoch = int(info.get("last_epoch", 0))
                logger.info("Resumed audio checkpoint at epoch %d.", initial_epoch)
            except Exception as exc:
                raise DatasetError(
                    f"Failed to load resume checkpoint from {latest_ckpt_path}: {exc}"
                ) from exc
        else:
            raise DatasetError(
                f"Cannot resume audio training: missing latest_checkpoint.keras or "
                f"checkpoint_info.json in {checkpoint_dir}."
            )
    else:
        model = AudioEfficientNetBuilder(effective_config).build()
        logger.info("Built and compiled new EfficientNetB0_Audio model.")

    callbacks = get_callbacks(effective_config)
    epochs = int(train_cfg.get("epochs", 20))

    raw_cw = metadata_summary.get("class_weights") if isinstance(metadata_summary, dict) else None
    class_weight = (
        {int(k): float(v) for k, v in raw_cw.items()}
        if isinstance(raw_cw, dict) and raw_cw
        else None
    )

    split_counts = metadata_summary.get("split_counts", {}) if isinstance(metadata_summary, dict) else {}
    has_val_data = val_ds is not None and split_counts.get("val", 1) > 0
    fit_val_ds = val_ds if has_val_data else None

    serializable_history: Dict[str, List[float]] = {}
    json_history_path = os.path.join(log_dir, "training_history.json")
    if resume and os.path.exists(json_history_path):
        try:
            with open(json_history_path, "r", encoding="utf-8") as f:
                loaded_hist = json.load(f)
            if isinstance(loaded_hist, dict):
                serializable_history = {
                    k: [float(v) for v in vals] for k, vals in loaded_hist.items()
                }
        except Exception as exc:
            logger.warning("Could not read prior training_history.json (%s); starting fresh.", exc)

    train_start = time.perf_counter()
    if initial_epoch < epochs:
        logger.info(
            "Starting EfficientNetB0_Audio fit: epochs=%d, initial_epoch=%d, class_weight=%s",
            epochs,
            initial_epoch,
            class_weight,
        )
        history_obj = model.fit(
            train_ds,
            validation_data=fit_val_ds,
            epochs=epochs,
            initial_epoch=initial_epoch,
            class_weight=class_weight,
            callbacks=callbacks,
            verbose=1,
        )
        new_history = {
            key: [float(v) for v in val_list]
            for key, val_list in history_obj.history.items()
        }
        serializable_history = (
            _merge_history(serializable_history, new_history) if resume else new_history
        )
    else:
        logger.warning(
            "Current epoch (%d) >= target epochs (%d); skipping model.fit().",
            initial_epoch,
            epochs,
        )
    training_duration_seconds = time.perf_counter() - train_start

    final_model_path = os.path.join(checkpoint_dir, "final_model.keras")
    model.save(final_model_path)
    logger.info("Saved final audio model to: %s", final_model_path)

    with open(json_history_path, "w", encoding="utf-8") as f:
        json.dump(serializable_history, f, indent=4)
    logger.info("Saved audio training history JSON to: %s", json_history_path)

    best_model_path = os.path.join(checkpoint_dir, "best_model.keras")
    eval_checkpoint_path = (
        best_model_path if os.path.isfile(best_model_path) else final_model_path
    )

    eval_metadata: Dict[str, Any] = dict(metadata_summary or {})
    eval_metadata.update(
        {
            "dataset_name": dataset_name,
            "dataset_version": dataset_version,
            "split_strategy": eval_metadata.get(
                "split_strategy", "connected_components_subject_and_clip"
            ),
            "normalization_mode": eval_metadata.get(
                "normalization_mode", "per_channel_zscore"
            ),
            "checkpoint_path": eval_checkpoint_path,
            "training_duration_seconds": round(float(training_duration_seconds), 3),
            "manifest_csv": os.path.abspath(manifest_csv),
            "alignment_csv": os.path.abspath(alignment_csv) if alignment_csv else None,
            "branch_name": "audio",
            "model_name": getattr(model, "name", "EfficientNetB0_Audio"),
        }
    )

    eval_cfg = train_cfg.get("evaluation", {}) or {}
    threshold = float(eval_cfg.get("threshold", 0.5))

    evaluation_results: Dict[str, Any] = {}
    has_test_data = test_ds is not None and split_counts.get("test", 1) > 0
    if has_test_data:
        evaluation_results = evaluate_branch_checkpoint(
            model_path=eval_checkpoint_path,
            test_dataset=test_ds,
            output_dir=eval_dir,
            branch_name="audio",
            metadata=eval_metadata,
            threshold=threshold,
            history=serializable_history or None,
        )
    else:
        logger.warning("Test dataset is empty or None; skipping branch evaluation.")

    return {
        "branch": "audio",
        "model_name": getattr(model, "name", "EfficientNetB0_Audio"),
        "outputs_root": outputs_root,
        "best_model_path": best_model_path if os.path.isfile(best_model_path) else None,
        "final_model_path": final_model_path,
        "checkpoint_path": eval_checkpoint_path,
        "history_json_path": json_history_path,
        "evaluation_dir": eval_dir,
        "training_duration_seconds": round(float(training_duration_seconds), 3),
        "history": serializable_history,
        "metadata": eval_metadata,
        "evaluation": evaluation_results,
    }
