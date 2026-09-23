"""Model evaluation pipeline script."""
import os
import json
import logging
from typing import Any, Dict
import numpy as np
import tensorflow as tf
import pandas as pd
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, precision_recall_curve, auc

# Use non-interactive Agg backend to avoid GUI issues in headless scripts
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from training.dataset_loader import load_datasets
from training.metrics import calculate_classification_metrics
from common.exceptions import DatasetError

logger = logging.getLogger(__name__)


def evaluate_model(model_path: str, test_data_dir: str, config: Dict[str, Any]) -> Dict[str, float]:
    """Evaluates a saved model against test data directories and saves metrics/plots.
    
    Args:
        model_path: Path to the saved Keras model file.
        test_data_dir: Folder containing processed test images.
        config: System parameters configuration.
        
    Returns:
        Dict[str, float]: Metrics dictionary summary.
    """
    logger.info(f"Starting evaluation of model: {model_path}")
    
    # 1. Load trained model
    try:
        model = tf.keras.models.load_model(model_path)
        logger.info("Successfully loaded model checkpoint.")
    except Exception as e:
        logger.critical(f"Failed to load model from {model_path}: {e}")
        raise DatasetError(f"Failed to load model checkpoint: {e}") from e
        
    # 2. Extract configurations
    paths = config.get("paths", {})
    outputs_root = paths.get("outputs_root", "outputs")
    
    train_cfg = config.get("training", {})
    eval_cfg = train_cfg.get("evaluation", {})
    threshold = eval_cfg.get("threshold", 0.5)
    
    # Overwrite batch size for evaluation if specified in training.yaml -> evaluation
    eval_batch_size = eval_cfg.get("batch_size", None)
    if eval_batch_size:
        config["training"]["batch_size"] = eval_batch_size
        
    # 3. Load test dataset
    logger.info(f"Loading test split from dataset root: {test_data_dir}")
    try:
        _, _, test_dataset = load_datasets(config)
    except Exception as e:
        logger.critical(f"Failed to load test dataset: {e}")
        raise DatasetError(f"Failed to initialize evaluation dataset loaders: {e}") from e
        
    # 4. Batch prediction loop
    y_true_list = []
    y_pred_list = []
    
    logger.info("Running inference on test dataset batches...")
    for step, (images, labels) in enumerate(test_dataset):
        try:
            preds = model.predict(images, verbose=0)
            y_true_list.extend(labels.numpy())
            y_pred_list.extend(preds.squeeze(-1))
        except Exception as pred_err:
            logger.error(f"Error during predictions at batch {step}: {pred_err}")
            raise
            
    y_true = np.array(y_true_list)
    y_pred = np.array(y_pred_list)
    
    if len(y_true) == 0:
        raise DatasetError("No test images were loaded or evaluated. Check if test split contains processed crops.")
        
    # 5. Calculate metrics
    metrics = calculate_classification_metrics(y_true, y_pred)
    
    y_pred_bin = (y_pred >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred_bin)
    report_dict = classification_report(y_true, y_pred_bin, target_names=["REAL", "FAKE"], output_dict=True, zero_division=0)
    report_str = classification_report(y_true, y_pred_bin, target_names=["REAL", "FAKE"], zero_division=0)
    
    logger.info("\nClassification Report:\n" + report_str)
    
    # 6. Save metrics and reports
    eval_dir = os.path.join(outputs_root, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)
    
    # Save JSON report
    metrics_json_path = os.path.join(eval_dir, "metrics.json")
    metrics_data = {
        "accuracy": metrics["accuracy"],
        "precision": metrics["precision"],
        "recall": metrics["recall"],
        "f1_score": metrics["f1_score"],
        "auc": metrics["auc"],
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict
    }
    
    try:
        with open(metrics_json_path, "w", encoding="utf-8") as f:
            json.dump(metrics_data, f, indent=4)
        logger.info(f"Evaluation metrics written to JSON: {metrics_json_path}")
    except Exception as e:
        logger.error(f"Failed to write evaluation metrics to JSON: {e}")
        
    # Save CSV report
    metrics_csv_path = os.path.join(eval_dir, "metrics.csv")
    try:
        metrics_df = pd.DataFrame([
            {"metric": "accuracy", "value": metrics["accuracy"]},
            {"metric": "precision", "value": metrics["precision"]},
            {"metric": "recall", "value": metrics["recall"]},
            {"metric": "f1_score", "value": metrics["f1_score"]},
            {"metric": "auc", "value": metrics["auc"]}
        ])
        metrics_df.to_csv(metrics_csv_path, index=False)
        logger.info(f"Evaluation metrics written to CSV: {metrics_csv_path}")
    except Exception as e:
        logger.error(f"Failed to write evaluation metrics to CSV: {e}")
        
    # 7. Generate and save plots
    
    # Plot 1: Confusion Matrix
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["REAL", "FAKE"])
    plt.yticks(tick_marks, ["REAL", "FAKE"])
    
    # Annotate matrix cells
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            cell_count = cm[i, j]
            cell_percent = (cell_count / cm[i, :].sum()) * 100 if cm[i, :].sum() > 0 else 0.0
            plt.text(
                j, i, f"{cell_count}\n({cell_percent:.1f}%)",
                horizontalalignment="center",
                color="white" if cell_count > thresh else "black"
            )
            
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    
    # Plot 2: ROC Curve
    plt.figure(figsize=(6, 5))
    if len(np.unique(y_true)) >= 2:
        fpr, tpr, _ = roc_curve(y_true, y_pred)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {roc_auc:.4f})")
    else:
        plt.plot([0, 1], [0, 1], color="darkorange", lw=2, label="ROC (single class data)")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic (ROC) Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, "roc_curve.png"), dpi=150)
    plt.close()
    
    # Plot 3: Precision-Recall Curve
    plt.figure(figsize=(6, 5))
    if len(np.unique(y_true)) >= 2:
        precision_vals, recall_vals, _ = precision_recall_curve(y_true, y_pred)
        pr_auc = auc(recall_vals, precision_vals)
        plt.plot(recall_vals, precision_vals, color="green", lw=2, label=f"PR curve (area = {pr_auc:.4f})")
    else:
        plt.plot([0, 1], [1, 0], color="green", lw=2, label="PR (single class data)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall (PR) Curve")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, "precision_recall_curve.png"), dpi=150)
    plt.close()
    
    # Plot 4 & 5: Epoch History Plots (Accuracy vs Epoch, Loss vs Epoch)
    history_json_path = os.path.join(outputs_root, "logs", "training_history.json")
    if os.path.exists(history_json_path):
        try:
            with open(history_json_path, "r", encoding="utf-8") as f:
                history = json.load(f)
                
            epochs_range = range(1, len(history.get("loss", [])) + 1)
            
            # Accuracy plot
            if "accuracy" in history:
                plt.figure(figsize=(6, 5))
                plt.plot(epochs_range, history["accuracy"], label="Training Accuracy")
                if "val_accuracy" in history:
                    plt.plot(epochs_range, history["val_accuracy"], label="Validation Accuracy")
                plt.title("Model Accuracy Over Epochs")
                plt.xlabel("Epoch")
                plt.ylabel("Accuracy")
                plt.legend(loc="lower right")
                plt.tight_layout()
                plt.savefig(os.path.join(eval_dir, "accuracy_epochs.png"), dpi=150)
                plt.close()
                
            # Loss plot
            if "loss" in history:
                plt.figure(figsize=(6, 5))
                plt.plot(epochs_range, history["loss"], label="Training Loss")
                if "val_loss" in history:
                    plt.plot(epochs_range, history["val_loss"], label="Validation Loss")
                plt.title("Model Loss Over Epochs")
                plt.xlabel("Epoch")
                plt.ylabel("Loss")
                plt.legend(loc="upper right")
                plt.tight_layout()
                plt.savefig(os.path.join(eval_dir, "loss_epochs.png"), dpi=150)
                plt.close()
                
            logger.info("Epoch training history plots generated successfully.")
        except Exception as hist_err:
            logger.warning(f"Failed to generate epoch curves from history: {hist_err}")
    else:
        logger.warning(f"Training history file not found at {history_json_path}. Skipping epoch curves.")
        
    logger.info(f"Model evaluation pipeline completed. Reports saved to: {eval_dir}")
    return metrics
