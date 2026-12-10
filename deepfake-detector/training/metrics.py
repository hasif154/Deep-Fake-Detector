"""Custom evaluation metrics and reporting helpers."""
import logging
from typing import Dict
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)

def calculate_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Computes binary classification metrics: Accuracy, Precision, Recall, Specificity, F1, and AUC.
    
    Args:
        y_true: Ground truth binary labels (0 or 1), shape (N,).
        y_pred: Predicted probability scores or binary predictions, shape (N,).
        
    Returns:
        Dict[str, float]: Calculated model evaluation metrics.
    """
    logger.info("Computing validation classification metrics...")
    
    # Flatten arrays to be sure
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred).ravel()
    
    if len(y_true) == 0:
        logger.warning("Empty ground truth array provided. Returning zero metrics.")
        return {
            "accuracy": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "specificity": 0.0,
            "f1_score": 0.0,
            "auc": 0.5
        }
        
    # Convert probability predictions to binary labels with 0.5 threshold
    y_true_bin = y_true.astype(int)
    y_pred_bin = (y_pred >= 0.5).astype(int)
    
    # Compute basic metrics
    accuracy = accuracy_score(y_true_bin, y_pred_bin)
    precision = precision_score(y_true_bin, y_pred_bin, zero_division=0)
    recall = recall_score(y_true_bin, y_pred_bin, zero_division=0)
    f1 = f1_score(y_true_bin, y_pred_bin, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y_true_bin, y_pred_bin, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    
    # Compute AUC. Handle edge cases where only one class is present in test set
    unique_classes = np.unique(y_true_bin)
    if len(unique_classes) < 2:
        logger.warning("Only one unique class present in ground truth. AUC is set to 0.5.")
        auc = 0.5
    else:
        try:
            auc = roc_auc_score(y_true_bin, y_pred)
        except Exception as e:
            logger.error(f"Failed to calculate ROC AUC: {e}")
            auc = 0.5
            
    metrics = {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "specificity": specificity,
        "f1_score": float(f1),
        "auc": float(auc)
    }
    
    logger.info(f"Classification Metrics: Accuracy={metrics['accuracy']:.4f}, "
                f"Precision={metrics['precision']:.4f}, Recall={metrics['recall']:.4f}, "
                f"Specificity={metrics['specificity']:.4f}, "
                f"F1={metrics['f1_score']:.4f}, AUC={metrics['auc']:.4f}")
                
    return metrics
