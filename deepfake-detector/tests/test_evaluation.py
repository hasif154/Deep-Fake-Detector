"""Unit tests for Phase 5 - Model Evaluation Framework."""
import os
import sys
import json
import pytest
import numpy as np
import cv2
import pandas as pd
import tensorflow as tf
import logging

logger = logging.getLogger(__name__)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from training.evaluate import evaluate_model
from training.trainer import train_model
from scripts.evaluate import find_latest_best_model_path, run_evaluation


@pytest.fixture
def mock_processed_dataset_dir(tmp_path):
    """Fixture to generate a temporary mock processed dataset structure for evaluation tests."""
    dataset_root = tmp_path / "mock_datasets"
    processed_dir = dataset_root / "processed"
    
    # Create real and fake directories
    real_dir = processed_dir / "real"
    fake_dir = processed_dir / "fake"
    
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate 3 real videos, 2 frames each
    for i in range(3):
        video_dir = real_dir / f"real_vid_{i}"
        video_dir.mkdir()
        for f in range(2):
            filepath = video_dir / f"frame_{f:04d}.jpg"
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            cv2.imwrite(str(filepath), img)
            
    # Generate 3 fake videos, 2 frames each
    for i in range(3):
        video_dir = fake_dir / f"fake_vid_{i}"
        video_dir.mkdir()
        for f in range(2):
            filepath = video_dir / f"frame_{f:04d}.jpg"
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            cv2.imwrite(str(filepath), img)
            
    return str(dataset_root)


def test_evaluate_model_e2e(mock_processed_dataset_dir, tmp_path):
    """Verifies that model evaluation successfully computes metrics and outputs all 5 plots."""
    outputs_dir = tmp_path / "outputs"
    
    config = {
        "random_seed": 42,
        "paths": {
            "dataset_root": mock_processed_dataset_dir,
            "outputs_root": str(outputs_dir)
        },
        "training": {
            "model_name": "mobilenet",
            "weights": None,
            "img_height": 224,
            "img_width": 224,
            "img_channels": 3,
            "batch_size": 2,
            "epochs": 1,
            "learning_rate": 0.001,
            "split_ratios": {"train": 0.5, "validation": 0.25, "test": 0.25},
            "head": {"dropout_rate": 0.2, "dense_units": 16},
            "model_checkpoint": {"enabled": True, "monitor": "val_loss", "save_best_only": True, "mode": "min"},
            "early_stopping": {"enabled": False},
            "reduce_lr": {"enabled": False},
            "csv_logger": {"enabled": True},
            "tensorboard": {"enabled": False},
            "evaluation": {
                "threshold": 0.5,
                "batch_size": 2
            }
        },
        "dataset_preparation": {
            "shuffle_buffer_size": 5,
            "cache": "memory",
            "prefetch": True,
            "augmentation": {
                "enabled": False
            }
        }
    }
    
    # 1. Train the model to produce best_model.keras and history files
    logger.info("Training a mock model to produce evaluation checkpoint...")
    train_model(config)
    
    best_model_path = os.path.join(str(outputs_dir), "checkpointer", "best_model.keras")
    assert os.path.exists(best_model_path)
    
    # 2. Run model evaluation
    logger.info("Executing evaluation pipeline...")
    metrics = evaluate_model(
        model_path=best_model_path,
        test_data_dir=mock_processed_dataset_dir,
        config=config
    )
    
    # 3. Verify returned metrics structure
    assert metrics is not None
    assert "accuracy" in metrics
    assert "auc" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
    
    # 4. Verify evaluation directory contents
    eval_dir = os.path.join(str(outputs_dir), "evaluation")
    assert os.path.exists(eval_dir)
    
    metrics_json_path = os.path.join(eval_dir, "metrics.json")
    metrics_csv_path = os.path.join(eval_dir, "metrics.csv")
    assert os.path.exists(metrics_json_path)
    assert os.path.exists(metrics_csv_path)
    
    # Verify JSON content
    with open(metrics_json_path, "r", encoding="utf-8") as f:
        metrics_data = json.load(f)
    assert "confusion_matrix" in metrics_data
    assert "classification_report" in metrics_data
    
    # Verify CSV content
    metrics_csv = pd.read_csv(metrics_csv_path)
    assert "metric" in metrics_csv.columns
    assert "value" in metrics_csv.columns
    assert len(metrics_csv) == 5
    
    # Verify all 5 PNG plot files are generated
    expected_plots = [
        "confusion_matrix.png",
        "roc_curve.png",
        "precision_recall_curve.png",
        "accuracy_epochs.png",
        "loss_epochs.png"
    ]
    for plot_name in expected_plots:
        plot_path = os.path.join(eval_dir, plot_name)
        assert os.path.exists(plot_path), f"Plot {plot_name} was not created."


def test_find_latest_best_model_path(tmp_path, monkeypatch):
    """Verifies resolving the path to the best model in the most recently modified experiment."""
    monkeypatch.setattr("scripts.evaluate.project_root", str(tmp_path))
    
    # Empty experiments directory or non-existing
    assert find_latest_best_model_path() is None
    
    # Create experiments dirs
    exp1 = tmp_path / "experiments" / "exp_001"
    exp2 = tmp_path / "experiments" / "exp_002"
    
    os.makedirs(exp1 / "checkpointer")
    os.makedirs(exp2 / "checkpointer")
    
    # Write mock best_model.keras files
    with open(exp1 / "checkpointer" / "best_model.keras", "w") as f:
        f.write("mock1")
    with open(exp2 / "checkpointer" / "best_model.keras", "w") as f:
        f.write("mock2")
        
    # Ensure exp_002 best model has a newer modification time
    os.utime(exp2 / "checkpointer" / "best_model.keras", (1000, 2000))
    os.utime(exp1 / "checkpointer" / "best_model.keras", (1000, 1000))
    
    latest_best = find_latest_best_model_path()
    assert latest_best is not None
    assert os.path.normpath(latest_best) == os.path.normpath(str(exp2 / "checkpointer" / "best_model.keras"))
