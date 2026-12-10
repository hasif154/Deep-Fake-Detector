"""CLI and orchestrator for manifest-driven MobileNetV2 visual branch training."""
import argparse
import json
import logging
import os
import random
import sys
import time
from typing import Any, Dict, List, Optional

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common.config import load_config
from common.exceptions import DatasetError
from common.file_utils import ensure_dir
from common.logger import setup_logging

logger = logging.getLogger("scripts.train_visual")


def _get_next_visual_exp_dir(base_dir: Optional[str] = None) -> str:
    experiments_dir = base_dir or os.path.join(project_root, "experiments")
    ensure_dir(experiments_dir)
    max_id = 0
    for item in os.listdir(experiments_dir):
        item_path = os.path.join(experiments_dir, item)
        if os.path.isdir(item_path) and item.startswith("visual_exp_"):
            try:
                exp_id = int(item[len("visual_exp_") :])
                max_id = max(max_id, exp_id)
            except ValueError:
                continue
    return os.path.normpath(os.path.join(experiments_dir, f"visual_exp_{max_id + 1:03d}"))


def _find_latest_visual_checkpoint_dir(base_dir: Optional[str] = None) -> str:
    experiments_dir = base_dir or os.path.join(project_root, "experiments")
    if not os.path.isdir(experiments_dir):
        raise DatasetError("No experiments directory found to resume visual training from.")

    latest_dir: Optional[str] = None
    latest_mtime = 0.0
    for item in os.listdir(experiments_dir):
        item_path = os.path.join(experiments_dir, item)
        if os.path.isdir(item_path) and item.startswith("visual_exp_"):
            info_path = os.path.join(item_path, "checkpointer", "checkpoint_info.json")
            if os.path.isfile(info_path):
                mtime = os.path.getmtime(info_path)
                if mtime > latest_mtime:
                    latest_mtime = mtime
                    latest_dir = item_path

    if latest_dir is None:
        raise DatasetError(
            "No visual experiment with checkpoint_info.json found in experiments/."
        )
    return latest_dir


def _apply_fine_tune_layers(model: Any, fine_tune_layers: int, learning_rate: float) -> None:
    """Unfreezes the top N layers of the backbone sub-model and recompiles."""
    import tensorflow as tf

    base_model = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model = layer
            break

    if base_model is None:
        logger.warning("Could not locate inner backbone model for fine-tuning.")
        return

    if fine_tune_layers > 0:
        base_model.trainable = True
        freeze_limit = max(0, len(base_model.layers) - fine_tune_layers)
        for idx, layer in enumerate(base_model.layers):
            layer.trainable = idx >= freeze_limit
        logger.info("Unfroze top %d layers of %s for fine-tuning.", fine_tune_layers, base_model.name)
    else:
        base_model.trainable = False
        logger.info("Kept %s backbone frozen.", base_model.name)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )


def _merge_and_save_history(
    history_dict: Dict[str, List[float]],
    logs_dir: str,
    resume: bool,
) -> Dict[str, List[float]]:
    import pandas as pd

    ensure_dir(logs_dir)
    json_path = os.path.join(logs_dir, "training_history.json")
    csv_path = os.path.join(logs_dir, "training_history.csv")

    serializable: Dict[str, List[float]] = {
        k: [float(v) for v in vals] for k, vals in history_dict.items()
    }

    if resume and os.path.isfile(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict):
                merged: Dict[str, List[float]] = dict(existing)
                for key, vals in serializable.items():
                    if key in merged and isinstance(merged[key], list):
                        merged[key].extend(vals)
                    else:
                        merged[key] = vals
                serializable = merged
        except Exception as exc:
            logger.warning("Failed to merge existing training_history.json (%s); overwriting.", exc)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=4)

    if not os.path.isfile(csv_path) and serializable:
        max_len = max((len(v) for v in serializable.values()), default=0)
        if max_len > 0:
            rows = []
            for epoch_idx in range(max_len):
                row = {"epoch": epoch_idx}
                for key, vals in serializable.items():
                    if epoch_idx < len(vals):
                        row[key] = vals[epoch_idx]
                rows.append(row)
            pd.DataFrame(rows).to_csv(csv_path, index=False)

    return serializable


def train_visual_model(
    config_dir: str,
    manifest_csv: str,
    alignment_csv: Optional[str] = None,
    output_dir: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    fine_tune_layers: Optional[int] = None,
    resume: bool = False,
    dataset_name: str = "multimodal_visual",
    dataset_version: str = "1.0",
) -> Dict[str, Any]:
    """Runs manifest-driven MobileNetV2 visual branch training and held-out evaluation."""
    import numpy as np
    import tensorflow as tf

    from training.branch_evaluator import evaluate_branch_checkpoint
    from training.callbacks import get_callbacks
    from training.manifest_dataset import load_visual_manifest_datasets
    from training.models.mobilenet import MobileNetV2Builder

    abs_config_dir = os.path.abspath(config_dir)
    logging_yaml = os.path.join(abs_config_dir, "logging.yaml")
    if os.path.isfile(logging_yaml):
        setup_logging(logging_yaml)

    config = load_config(abs_config_dir)
    config.setdefault("paths", {})
    config.setdefault("model", {})
    config.setdefault("training", {})

    if output_dir:
        exp_dir = os.path.abspath(output_dir)
    elif resume:
        exp_dir = _find_latest_visual_checkpoint_dir()
    else:
        exp_dir = _get_next_visual_exp_dir()

    ensure_dir(exp_dir)
    ensure_dir(os.path.join(exp_dir, "checkpointer"))
    ensure_dir(os.path.join(exp_dir, "logs"))

    config["paths"]["outputs_root"] = exp_dir
    config["training"]["resume"] = bool(resume)
    config["training"]["model_name"] = "mobilenet"
    config["model"]["backbone"] = "mobilenetv2"

    if epochs is not None:
        config["training"]["epochs"] = int(epochs)
    if batch_size is not None:
        config["training"]["batch_size"] = int(batch_size)
    if fine_tune_layers is not None:
        config["model"]["fine_tune_layers"] = int(fine_tune_layers)

    seed = int(config.get("random_seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

    train_ds, val_ds, test_ds, metadata_summary = load_visual_manifest_datasets(
        manifest_csv=manifest_csv,
        alignment_csv=alignment_csv,
        config=config,
    )

    if not metadata_summary.get("identity_independent_valid", False):
        logger.warning(
            "Proceeding with INVALID identity split (overlapping subjects=%s, clips=%s). "
            "Results will be marked invalid in experiment_metadata.json.",
            metadata_summary.get("overlapping_subjects"),
            metadata_summary.get("overlapping_clips"),
        )

    checkpointer_dir = os.path.join(exp_dir, "checkpointer")
    latest_ckpt_path = os.path.join(checkpointer_dir, "latest_checkpoint.keras")
    ckpt_info_path = os.path.join(checkpointer_dir, "checkpoint_info.json")
    best_model_path = os.path.join(checkpointer_dir, "best_model.keras")
    final_model_path = os.path.join(checkpointer_dir, "final_model.keras")

    initial_epoch = 0
    if resume:
        if not (os.path.isfile(latest_ckpt_path) and os.path.isfile(ckpt_info_path)):
            raise DatasetError(
                f"Cannot resume visual training: missing {latest_ckpt_path} or {ckpt_info_path}."
            )
        model = tf.keras.models.load_model(latest_ckpt_path)
        with open(ckpt_info_path, "r", encoding="utf-8") as f:
            ckpt_info = json.load(f)
        initial_epoch = int(ckpt_info.get("last_epoch", 0))
        if fine_tune_layers is not None:
            lr = float(config["training"].get("learning_rate", 1e-4))
            _apply_fine_tune_layers(model, int(fine_tune_layers), learning_rate=lr)
        logger.info("Resumed visual checkpoint from epoch %d (%s).", initial_epoch, latest_ckpt_path)
    else:
        model = MobileNetV2Builder(config).build()

    callbacks = get_callbacks(config)
    target_epochs = int(config["training"].get("epochs", 20))
    has_val = metadata_summary["sample_counts"].get("val", 0) > 0
    validation_data = val_ds if has_val else None

    if not has_val:
        logger.warning("Validation split is empty; switching monitor callbacks to 'loss'.")
        for cb in callbacks:
            if hasattr(cb, "monitor") and isinstance(cb.monitor, str) and cb.monitor.startswith("val_"):
                cb.monitor = cb.monitor[len("val_") :]

    raw_history: Dict[str, List[float]] = {}
    t_start = time.perf_counter()
    if initial_epoch < target_epochs:
        history_obj = model.fit(
            train_ds,
            validation_data=validation_data,
            epochs=target_epochs,
            initial_epoch=initial_epoch,
            class_weight=metadata_summary.get("class_weights"),
            callbacks=callbacks,
            verbose=1,
        )
        raw_history = history_obj.history
    else:
        logger.warning(
            "initial_epoch (%d) >= target epochs (%d); skipping model.fit().",
            initial_epoch,
            target_epochs,
        )
    training_duration_seconds = float(time.perf_counter() - t_start)

    model.save(final_model_path)
    logger.info("Saved final visual model to %s", final_model_path)

    logs_dir = os.path.join(exp_dir, "logs")
    merged_history = _merge_and_save_history(raw_history, logs_dir=logs_dir, resume=resume)

    eval_checkpoint = best_model_path if os.path.isfile(best_model_path) else final_model_path
    eval_metadata: Dict[str, Any] = {
        **metadata_summary,
        "dataset_name": dataset_name,
        "dataset_version": dataset_version,
        "training_duration_seconds": training_duration_seconds,
        "fine_tune_layers": int(config["model"].get("fine_tune_layers", 0)),
        "epochs_target": target_epochs,
        "batch_size": int(config["training"].get("batch_size", 32)),
    }

    eval_summary: Optional[Dict[str, Any]] = None
    if metadata_summary["sample_counts"].get("test", 0) > 0:
        eval_dir = os.path.join(exp_dir, "evaluation")
        threshold = float(config["training"].get("evaluation", {}).get("threshold", 0.5))
        eval_summary = evaluate_branch_checkpoint(
            model_path=eval_checkpoint,
            test_dataset=test_ds,
            output_dir=eval_dir,
            branch_name="visual_mobilenetv2",
            metadata=eval_metadata,
            threshold=threshold,
            history=merged_history or None,
        )
    else:
        logger.warning("Test split is empty; skipping held-out test evaluation.")

    return {
        "output_dir": exp_dir,
        "best_model_path": best_model_path if os.path.isfile(best_model_path) else None,
        "final_model_path": final_model_path,
        "latest_checkpoint_path": latest_ckpt_path if os.path.isfile(latest_ckpt_path) else None,
        "history": merged_history,
        "metadata_summary": metadata_summary,
        "evaluation": eval_summary,
        "training_duration_seconds": training_duration_seconds,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and evaluate the MobileNetV2 visual deepfake detection branch from a dataset manifest."
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        help="Path to configuration directory containing split YAML files.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="Path to visual_manifest.csv or master_manifest.csv.",
    )
    parser.add_argument(
        "--alignment-csv",
        type=str,
        default=None,
        help="Optional path to alignment_metadata.csv produced by prepare_multimodal_dataset.py.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Directory to store checkpoints, logs, and evaluation outputs.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override target number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override training and evaluation batch size.",
    )
    parser.add_argument(
        "--fine-tune-layers",
        type=int,
        default=None,
        help="Number of top backbone layers to unfreeze (0 keeps backbone frozen).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from latest_checkpoint.keras in --output-dir (or latest visual_exp_*).",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="multimodal_visual",
        help="Dataset name recorded in experiment_metadata.json.",
    )
    parser.add_argument(
        "--dataset-version",
        type=str,
        default="1.0",
        help="Dataset version recorded in experiment_metadata.json.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        train_visual_model(
            config_dir=args.config_dir,
            manifest_csv=args.manifest,
            alignment_csv=args.alignment_csv,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            fine_tune_layers=args.fine_tune_layers,
            resume=args.resume,
            dataset_name=args.dataset_name,
            dataset_version=args.dataset_version,
        )
    except Exception as exc:
        logger.critical("Visual training failed: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
