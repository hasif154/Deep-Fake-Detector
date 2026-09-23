"""Unit tests for Phase 4.5 - MobileNetV2 Transfer Learning Training Framework & Resume Support."""
import os
import sys
import json
import pytest
import numpy as np
import cv2
import tensorflow as tf
import logging

logger = logging.getLogger(__name__)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from training.models.mobilenet import MobileNetV2Builder
from training.callbacks import get_callbacks
from training.metrics import calculate_classification_metrics
from training.trainer import train_model
from scripts.train import (
    get_next_experiment_dir,
    find_latest_checkpoint_dir,
    copy_configuration_files,
    run_training
)


@pytest.fixture
def mock_training_dataset_dir(tmp_path):
    """Fixture to generate a temporary mock processed dataset structure for training tests."""
    dataset_root = tmp_path / "mock_datasets"
    processed_dir = dataset_root / "processed"
    
    # Create real and fake directories
    real_dir = processed_dir / "real"
    fake_dir = processed_dir / "fake"
    
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate 2 real videos, 2 frames each
    for i in range(2):
        video_dir = real_dir / f"real_vid_{i}"
        video_dir.mkdir()
        for f in range(2):
            filepath = video_dir / f"frame_{f:04d}.jpg"
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            cv2.imwrite(str(filepath), img)
            
    # Generate 2 fake videos, 2 frames each
    for i in range(2):
        video_dir = fake_dir / f"fake_vid_{i}"
        video_dir.mkdir()
        for f in range(2):
            filepath = video_dir / f"frame_{f:04d}.jpg"
            img = np.zeros((224, 224, 3), dtype=np.uint8)
            cv2.imwrite(str(filepath), img)
            
    return str(dataset_root)


def test_calculate_classification_metrics():
    """Verifies precision, recall, accuracy, f1_score, and AUC calculation."""
    # Scenario 1: Perfect predictions
    y_true = np.array([0, 1, 0, 1])
    y_pred = np.array([0.1, 0.9, 0.2, 0.8])
    metrics = calculate_classification_metrics(y_true, y_pred)
    
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["auc"] == 1.0
    
    # Scenario 2: Semi-wrong predictions
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0.9, 0.1, 0.1, 0.9]) # elements 0 and 2 are incorrect
    metrics = calculate_classification_metrics(y_true, y_pred)
    
    assert metrics["accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    
    # Scenario 3: Single class ground truth (should set AUC to 0.5 gracefully)
    y_true = np.array([0, 0, 0])
    y_pred = np.array([0.1, 0.2, 0.3])
    metrics = calculate_classification_metrics(y_true, y_pred)
    assert metrics["auc"] == 0.5


def test_mobilenet_v2_builder():
    """Verifies that MobileNetV2Builder builds a compiled model with a frozen backbone."""
    config = {
        "random_seed": 42,
        "training": {
            "model_name": "mobilenet",
            "weights": None,
            "img_height": 224,
            "img_width": 224,
            "img_channels": 3,
            "learning_rate": 0.0001,
            "head": {
                "dropout_rate": 0.5,
                "dense_units": 64
            }
        }
    }
    
    builder = MobileNetV2Builder(config)
    model = builder.build()
    
    assert isinstance(model, tf.keras.Model)
    assert model.name == "MobileNetV2_Transfer"
    
    # Confirm presence of the custom head and model shape
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 1)
    
    # Find base model layer and verify it is frozen
    base_model_layer = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model_layer = layer
            break
            
    assert base_model_layer is not None
    assert base_model_layer.trainable is False


def test_get_callbacks(tmp_path):
    """Verifies callbacks creation based on config parameters."""
    outputs_dir = tmp_path / "outputs"
    config = {
        "paths": {"outputs_root": str(outputs_dir)},
        "training": {
            "resume": False,
            "model_checkpoint": {"enabled": True, "monitor": "val_loss", "save_best_only": True, "mode": "min"},
            "early_stopping": {"enabled": True, "monitor": "val_loss", "patience": 3, "mode": "min"},
            "reduce_lr": {"enabled": True, "monitor": "val_loss", "factor": 0.2, "patience": 2, "min_lr": 1e-6, "mode": "min"},
            "csv_logger": {"enabled": True},
            "tensorboard": {"enabled": True}
        }
    }
    
    callbacks = get_callbacks(config)
    
    # Assert callbacks (including custom CheckpointManagerCallback) are instantiated
    # ModelCheckpoint, CheckpointManager, EarlyStopping, ReduceLROnPlateau, CSVLogger, TensorBoard = 6
    assert len(callbacks) == 6
    callback_classes = [cb.__class__.__name__ for cb in callbacks]
    
    assert "ModelCheckpoint" in callback_classes
    assert "CheckpointManagerCallback" in callback_classes
    assert "EarlyStopping" in callback_classes
    assert "ReduceLROnPlateau" in callback_classes
    assert "CSVLogger" in callback_classes
    assert "TensorBoard" in callback_classes


def test_train_model_e2e(mock_training_dataset_dir, tmp_path):
    """Verifies end-to-end single-epoch train run on a tiny mock dataset."""
    outputs_dir = tmp_path / "outputs"
    
    config = {
        "random_seed": 42,
        "paths": {
            "dataset_root": mock_training_dataset_dir,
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
            "head": {"dropout_rate": 0.2, "dense_units": 32},
            "model_checkpoint": {"enabled": True, "monitor": "val_loss", "save_best_only": True, "mode": "min"},
            "early_stopping": {"enabled": True, "monitor": "val_loss", "patience": 1, "mode": "min"},
            "reduce_lr": {"enabled": False},
            "csv_logger": {"enabled": True},
            "tensorboard": {"enabled": False}
        },
        "dataset_preparation": {
            "shuffle_buffer_size": 5,
            "cache": "memory",
            "prefetch": True,
            "augmentation": {
                "enabled": True,
                "random_flip_horizontal": True,
                "random_brightness": 0.1
            }
        }
    }
    
    history = train_model(config)
    
    assert history is not None
    assert "loss" in history.history
    
    # Check that model weights and checkpoints were successfully saved
    final_model_path = os.path.join(str(outputs_dir), "checkpointer", "final_model.keras")
    best_model_path = os.path.join(str(outputs_dir), "checkpointer", "best_model.keras")
    latest_checkpoint_path = os.path.join(str(outputs_dir), "checkpointer", "latest_checkpoint.keras")
    checkpoint_info_path = os.path.join(str(outputs_dir), "checkpointer", "checkpoint_info.json")
    csv_history_path = os.path.join(str(outputs_dir), "logs", "training_history.csv")
    
    assert os.path.exists(final_model_path)
    assert os.path.exists(best_model_path)
    assert os.path.exists(latest_checkpoint_path)
    assert os.path.exists(checkpoint_info_path)
    assert os.path.exists(csv_history_path)


def test_experiment_dir_increment(tmp_path, monkeypatch):
    """Verifies that the experiment directory path auto-increments based on existing runs."""
    monkeypatch.setattr("scripts.train.project_root", str(tmp_path))
    
    # Verify exp_001 is allocated first
    dir1 = get_next_experiment_dir()
    assert os.path.basename(dir1) == "exp_001"
    
    # Create the folder to simulate a complete run
    os.makedirs(dir1, exist_ok=True)
    
    # Next allocation should increment to exp_002
    dir2 = get_next_experiment_dir()
    assert os.path.basename(dir2) == "exp_002"


def test_interrupted_run_and_resume(mock_training_dataset_dir, tmp_path, monkeypatch):
    """Simulates training interruption and verifies resuming continues from the correct epoch."""
    # Monkeypatch project_root to ensure we run inside the temporary directory
    monkeypatch.setattr("scripts.train.project_root", str(tmp_path))
    
    # 1. Create a mock config folder with YAML configurations
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    
    config_yaml_content = f"""
experiment_name: "test_run"
random_seed: 42
paths:
  dataset_root: "{mock_training_dataset_dir.replace(os.sep, '/')}"
  models_root: "models"
  outputs_root: "outputs"
"""
    dataset_yaml_content = """
preprocessing:
  supported_extensions: [".jpg"]
dataset_preparation:
  shuffle_buffer_size: 5
  cache: "memory"
  prefetch: true
  augmentation:
    enabled: false
"""
    training_yaml_content = """
training:
  model_name: "mobilenet"
  weights: null
  img_height: 224
  img_width: 224
  img_channels: 3
  batch_size: 2
  epochs: 1
  learning_rate: 0.001
  split_ratios: {train: 0.5, validation: 0.25, test: 0.25}
  resume: false
  resume_experiment: null
  head: {dropout_rate: 0.1}
  model_checkpoint: {enabled: true, monitor: "loss", save_best_only: true, mode: "min"}
  early_stopping: {enabled: false}
  reduce_lr: {enabled: false}
  csv_logger: {enabled: true}
  tensorboard: {enabled: false}
"""
    logging_yaml_content = """
version: 1
disable_existing_loggers: False
formatters:
  standard: {format: "%(asctime)s [%(levelname)s] %(name)s: %(message)s"}
handlers:
  console: {class: "logging.StreamHandler", formatter: "standard", level: "INFO"}
root: {level: "INFO", handlers: ["console"]}
"""
    inference_yaml_content = """
inference:
  model_path: "models/final_model.keras"
"""
    
    with open(config_dir / "config.yaml", "w") as f:
        f.write(config_yaml_content)
    with open(config_dir / "dataset.yaml", "w") as f:
        f.write(dataset_yaml_content)
    with open(config_dir / "training.yaml", "w") as f:
        f.write(training_yaml_content)
    with open(config_dir / "logging.yaml", "w") as f:
        f.write(logging_yaml_content)
    with open(config_dir / "inference.yaml", "w") as f:
        f.write(inference_yaml_content)

        
    # 2. Run first train (1 epoch)
    logger.info("Executing initial training run (epoch 1)...")
    run_training(config_dir=str(config_dir))
    
    exp_001_dir = tmp_path / "experiments" / "exp_001"
    info_path = exp_001_dir / "checkpointer" / "checkpoint_info.json"
    latest_checkpoint_path = exp_001_dir / "checkpointer" / "latest_checkpoint.keras"
    csv_path = exp_001_dir / "logs" / "training_history.csv"
    
    assert os.path.exists(info_path)
    assert os.path.exists(latest_checkpoint_path)
    
    with open(info_path, "r") as f:
        info = json.load(f)
    assert info["last_epoch"] == 1
    
    # Read CSV lines (filtering out empty lines for cross-platform compatibility)
    with open(csv_path, "r") as f:
        csv_lines_1 = [line for line in f.readlines() if line.strip()]
    assert len(csv_lines_1) == 2 # Header + epoch 0
    
    # 3. Modify active training config to set epochs=2 and resume=True
    training_yaml_content_resume = training_yaml_content.replace("epochs: 1", "epochs: 2")
    training_yaml_content_resume = training_yaml_content_resume.replace("resume: false", "resume: true")
    
    with open(config_dir / "training.yaml", "w") as f:
        f.write(training_yaml_content_resume)
        
    # 4. Resume training (runs epoch 2)
    logger.info("Executing resume training run (epoch 2)...")
    run_training(config_dir=str(config_dir))
    
    # 5. Verify resume outputs
    with open(info_path, "r") as f:
        info_res = json.load(f)
    assert info_res["last_epoch"] == 2
    
    # Verify CSV logger appended successfully (filtering out empty lines for cross-platform compatibility)
    with open(csv_path, "r") as f:
        csv_lines_2 = [line for line in f.readlines() if line.strip()]
    assert len(csv_lines_2) == 3 # Header + epoch 0 + epoch 1
