"""Shared branch evaluator for trained visual, audio, and multimodal checkpoints."""
import json
import logging
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from common.exceptions import DatasetError
from common.file_utils import ensure_dir
from training.metrics import calculate_classification_metrics

logger = logging.getLogger(__name__)


def _to_json_safe(obj: Any) -> Any:
    """Recursively converts numpy/path/set values into JSON-serializable types."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (bool, int, float, str)) or obj is None:
        return obj
    return str(obj)


def _compute_path_size_mb(path: str) -> float:
    if os.path.isfile(path):
        return float(os.path.getsize(path) / (1024.0 * 1024.0))
    if os.path.isdir(path):
        total = 0
        for root, _, files in os.walk(path):
            for fname in files:
                fpath = os.path.join(root, fname)
                if os.path.isfile(fpath):
                    total += os.path.getsize(fpath)
        return float(total / (1024.0 * 1024.0))
    return 0.0


def _compute_metrics_at_threshold(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> Dict[str, float]:
    if abs(threshold - 0.5) < 1e-12:
        return calculate_classification_metrics(y_true, y_pred)

    y_true_bin = np.asarray(y_true).ravel().astype(int)
    y_pred_flat = np.asarray(y_pred).ravel()
    y_pred_bin = (y_pred_flat >= threshold).astype(int)

    accuracy = accuracy_score(y_true_bin, y_pred_bin)
    precision = precision_score(y_true_bin, y_pred_bin, zero_division=0)
    recall = recall_score(y_true_bin, y_pred_bin, zero_division=0)
    f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
    tn, fp, _, _ = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    if len(np.unique(y_true_bin)) < 2:
        roc_auc = 0.5
    else:
        try:
            roc_auc = float(roc_auc_score(y_true_bin, y_pred_flat))
        except Exception:
            roc_auc = 0.5

    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": specificity,
        "f1_score": float(f1),
        "auc": float(roc_auc),
    }


def _save_confusion_matrix_plot(cm: np.ndarray, out_path: str, branch_name: str) -> None:
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"Confusion Matrix ({branch_name})")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["REAL", "FAKE"])
    plt.yticks(tick_marks, ["REAL", "FAKE"])

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        row_sum = cm[i, :].sum()
        for j in range(cm.shape[1]):
            cell_count = int(cm[i, j])
            cell_pct = (cell_count / row_sum) * 100.0 if row_sum > 0 else 0.0
            plt.text(
                j,
                i,
                f"{cell_count}\n({cell_pct:.1f}%)",
                horizontalalignment="center",
                verticalalignment="center",
                color="white" if cell_count > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_roc_curve_plot(
    y_true: np.ndarray, y_pred: np.ndarray, out_path: str, branch_name: str
) -> None:
    plt.figure(figsize=(6, 5))
    if len(np.unique(y_true)) >= 2:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc_val = auc(fpr, tpr)
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC (AUC = {roc_auc_val:.4f})")
    else:
        plt.plot([0, 1], [0, 1], color="darkorange", lw=2, label="ROC (single class)")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve ({branch_name})")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_pr_curve_plot(
    y_true: np.ndarray, y_pred: np.ndarray, out_path: str, branch_name: str
) -> None:
    plt.figure(figsize=(6, 5))
    if len(np.unique(y_true)) >= 2:
        precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_pred)
        pr_auc_val = auc(recall_vals, precision_vals)
        plt.plot(recall_vals, precision_vals, color="green", lw=2, label=f"PR (AUC = {pr_auc_val:.4f})")
    else:
        plt.plot([0, 1], [1, 0], color="green", lw=2, label="PR (single class)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve ({branch_name})")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


def _save_history_plots(
    history_dict: Dict[str, List[float]],
    output_dir: str,
    branch_name: str,
) -> List[str]:
    saved: List[str] = []
    acc_values = history_dict.get("accuracy") or history_dict.get("binary_accuracy")
    val_acc_values = history_dict.get("val_accuracy") or history_dict.get("val_binary_accuracy")
    if acc_values:
        epochs_range = range(1, len(acc_values) + 1)
        plt.figure(figsize=(6, 5))
        plt.plot(epochs_range, acc_values, label="Train Accuracy")
        if val_acc_values:
            plt.plot(epochs_range, val_acc_values, label="Validation Accuracy")
        plt.title(f"Accuracy Over Epochs ({branch_name})")
        plt.xlabel("Epoch")
        plt.ylabel("Accuracy")
        plt.legend(loc="lower right")
        plt.tight_layout()
        acc_path = os.path.join(output_dir, "accuracy_epochs.png")
        plt.savefig(acc_path, dpi=150)
        plt.close()
        saved.append(acc_path)

    loss_values = history_dict.get("loss")
    val_loss_values = history_dict.get("val_loss")
    if loss_values:
        epochs_range = range(1, len(loss_values) + 1)
        plt.figure(figsize=(6, 5))
        plt.plot(epochs_range, loss_values, label="Train Loss")
        if val_loss_values:
            plt.plot(epochs_range, val_loss_values, label="Validation Loss")
        plt.title(f"Loss Over Epochs ({branch_name})")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend(loc="upper right")
        plt.tight_layout()
        loss_path = os.path.join(output_dir, "loss_epochs.png")
        plt.savefig(loss_path, dpi=150)
        plt.close()
        saved.append(loss_path)

    return saved


def evaluate_branch_checkpoint(
    model_path: str,
    test_dataset: tf.data.Dataset,
    output_dir: str,
    branch_name: str,
    metadata: Dict[str, Any],
    threshold: float = 0.5,
    history: Optional[Dict[str, List[float]]] = None,
) -> Dict[str, Any]:
    """Evaluates a saved branch checkpoint on a held-out test dataset.

    Loads the Keras checkpoint with ``compile=False``, measures batched inference
    latency after a 1-batch warmup, computes binary classification metrics
    including specificity, and exports plots, metrics, and experiment metadata.
    """
    if not model_path or not os.path.exists(model_path):
        raise DatasetError(f"Model checkpoint not found: {model_path}")

    ensure_dir(output_dir)
    logger.info("Evaluating branch '%s' checkpoint: %s", branch_name, model_path)

    try:
        model = tf.keras.models.load_model(model_path, compile=False)
    except Exception as exc:
        raise DatasetError(f"Failed to load model checkpoint {model_path}: {exc}") from exc

    model_size_mb = _compute_path_size_mb(model_path)
    parameters = int(model.count_params())

    y_true_parts: List[np.ndarray] = []
    y_pred_parts: List[np.ndarray] = []
    total_infer_sec = 0.0
    num_batches = 0
    total_samples = 0

    for step, batch in enumerate(test_dataset):
        if isinstance(batch, (tuple, list)) and len(batch) >= 2:
            x_batch, y_batch = batch[0], batch[1]
        else:
            raise DatasetError("test_dataset must yield (inputs, labels) batches.")

        if step == 0:
            _ = model(x_batch, training=False)

        t0 = time.perf_counter()
        preds = model(x_batch, training=False)
        t1 = time.perf_counter()

        preds_np = np.asarray(preds.numpy() if hasattr(preds, "numpy") else preds).reshape(-1)
        labels_np = np.asarray(y_batch.numpy() if hasattr(y_batch, "numpy") else y_batch).reshape(-1)

        total_infer_sec += max(0.0, t1 - t0)
        num_batches += 1
        total_samples += int(len(labels_np))
        y_true_parts.append(labels_np)
        y_pred_parts.append(preds_np)

    if total_samples == 0:
        raise DatasetError("No test samples found in test_dataset.")

    y_true = np.concatenate(y_true_parts).astype(int)
    y_pred = np.concatenate(y_pred_parts).astype(float)

    avg_latency_ms = float((total_infer_sec / total_samples) * 1000.0)
    avg_batch_latency_ms = float((total_infer_sec / max(1, num_batches)) * 1000.0)

    metrics = _compute_metrics_at_threshold(y_true, y_pred, threshold=threshold)
    y_pred_bin = (y_pred >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_bin, labels=[0, 1])
    report_dict = classification_report(
        y_true,
        y_pred_bin,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        output_dict=True,
        zero_division=0,
    )

    meta = metadata or {}
    identity_valid = bool(meta.get("identity_independent_valid", False))
    if not identity_valid:
        logger.warning(
            "Branch '%s' evaluation marked INVALID due to identity/clip overlap: "
            "subjects=%s, clips=%s",
            branch_name,
            meta.get("overlapping_subjects", []),
            meta.get("overlapping_clips", []),
        )

    metrics_json_path = os.path.join(output_dir, "metrics.json")
    metrics_payload = {
        "branch_name": branch_name,
        "threshold": float(threshold),
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "specificity": metrics["specificity"],
        "f1_score": metrics["f1_score"],
        "auc": metrics["auc"],
        "roc_auc": metrics["auc"],
        "avg_latency_ms": avg_latency_ms,
        "latency_ms": avg_latency_ms,
        "avg_batch_latency_ms": avg_batch_latency_ms,
        "model_size_mb": model_size_mb,
        "parameters": parameters,
        "num_test_samples": int(total_samples),
        "identity_independent_valid": identity_valid,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
    }
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(_to_json_safe(metrics_payload), f, indent=4)

    metrics_csv_path = os.path.join(output_dir, "metrics.csv")
    metrics_rows = [
        {"metric": "accuracy", "value": metrics["accuracy"]},
        {"metric": "precision", "value": metrics["precision"]},
        {"metric": "recall", "value": metrics["recall"]},
        {"metric": "specificity", "value": metrics["specificity"]},
        {"metric": "f1_score", "value": metrics["f1_score"]},
        {"metric": "auc", "value": metrics["auc"]},
        {"metric": "avg_latency_ms", "value": avg_latency_ms},
        {"metric": "model_size_mb", "value": model_size_mb},
        {"metric": "parameters", "value": float(parameters)},
    ]
    pd.DataFrame(metrics_rows).to_csv(metrics_csv_path, index=False)

    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    roc_path = os.path.join(output_dir, "roc_curve.png")
    pr_path = os.path.join(output_dir, "precision_recall_curve.png")
    _save_confusion_matrix_plot(cm, cm_path, branch_name)
    _save_roc_curve_plot(y_true, y_pred, roc_path, branch_name)
    _save_pr_curve_plot(y_true, y_pred, pr_path, branch_name)

    plot_paths = [cm_path, roc_path, pr_path]
    if history is not None:
        hist_dict = history.history if hasattr(history, "history") else dict(history)
        plot_paths.extend(_save_history_plots(hist_dict, output_dir, branch_name))

    experiment_metadata = {
        "branch_name": branch_name,
        "dataset_name": meta.get("dataset_name", "unknown"),
        "dataset_version": meta.get("dataset_version", "unknown"),
        "split_strategy": meta.get("split_strategy", "connected_components_subject_and_clip"),
        "sample_counts": meta.get("sample_counts", meta.get("split_counts", {})),
        "split_counts": meta.get("split_counts", meta.get("sample_counts", {})),
        "identity_counts": meta.get("identity_counts", {}),
        "class_distribution": meta.get("class_distribution", {}),
        "normalization_mode": meta.get("normalization_mode", "unknown"),
        "checkpoint_path": os.path.abspath(model_path),
        "model_size_mb": model_size_mb,
        "parameters": parameters,
        "training_duration_seconds": meta.get(
            "training_duration_seconds", meta.get("training_duration")
        ),
        "identity_independent_valid": identity_valid,
        "validation_status": "VALID" if identity_valid else "INVALID_IDENTITY_OVERLAP",
        "overlapping_subjects": meta.get("overlapping_subjects", []),
        "overlapping_clips": meta.get("overlapping_clips", []),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    exp_meta_path = os.path.join(output_dir, "experiment_metadata.json")
    with open(exp_meta_path, "w", encoding="utf-8") as f:
        json.dump(_to_json_safe(experiment_metadata), f, indent=4)

    logger.info(
        "Evaluation complete for '%s': acc=%.4f, prec=%.4f, rec=%.4f, spec=%.4f, f1=%.4f, auc=%.4f, "
        "latency=%.3f ms/sample, size=%.2f MB, params=%d, identity_valid=%s",
        branch_name,
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["specificity"],
        metrics["f1_score"],
        metrics["auc"],
        avg_latency_ms,
        model_size_mb,
        parameters,
        identity_valid,
    )

    return {
        **metrics_payload,
        "identity_independent_valid": identity_valid,
        "validation_status": experiment_metadata["validation_status"],
        "output_dir": os.path.abspath(output_dir),
        "artifacts": {
            "metrics_json": metrics_json_path,
            "metrics_csv": metrics_csv_path,
            "experiment_metadata_json": exp_meta_path,
            "plots": plot_paths,
        },
    }
