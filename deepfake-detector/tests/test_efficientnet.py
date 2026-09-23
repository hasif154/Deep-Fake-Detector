"""Unit tests for Phase 6 - EfficientNetB0 Transfer Learning Framework & Fine-Tuning."""
import os
import sys
import pytest
import numpy as np
import cv2
import tensorflow as tf
import logging

logger = logging.getLogger(__name__)

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from training.models.efficientnet import EfficientNetBuilder
from training.trainer import train_model
from training.evaluate import evaluate_model


@pytest.fixture
def mock_processed_dataset_dir(tmp_path):
    """Fixture to generate a temporary mock processed dataset structure for EfficientNet tests."""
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


def test_efficientnet_builder_creation():
    """Verifies that EfficientNetBuilder builds a compiled Keras model with frozen backbone by default."""
    config = {
        "random_seed": 42,
        "training": {
            "model_name": "efficientnet",
            "weights": None,
            "img_height": 224,
            "img_width": 224,
            "img_channels": 3,
            "learning_rate": 0.0001,
            "head": {
                "dropout_rate": 0.5,
                "dense_units": 32
            }
        },
        "model": {
            "backbone": "efficientnetb0",
            "fine_tune_layers": 0,
            "weights": None
        }
    }
    
    builder = EfficientNetBuilder(config)
    model = builder.build()
    
    assert isinstance(model, tf.keras.Model)
    assert model.name == "EfficientNetB0_Transfer"
    assert model.input_shape == (None, 224, 224, 3)
    assert model.output_shape == (None, 1)
    
    # Ensure backbone model layers are frozen
    base_model_layer = None
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            base_model_layer = layer
            break
            
    assert base_model_layer is not None
    # Fully frozen check
    assert base_model_layer.trainable is False


def test_efficientnet_fine_tuning_config():
    """Verifies that setting fine_tune_layers > 0 unfreezes the top N layers of the backbone."""
    config_frozen = {
        "random_seed": 42,
        "training": {"learning_rate": 0.0001, "head": {}},
        "model": {
            "backbone": "efficientnetb0",
            "fine_tune_layers": 0,
            "weights": None
        }
    }
    
    config_finetuned = {
        "random_seed": 42,
        "training": {"learning_rate": 0.0001, "head": {}},
        "model": {
            "backbone": "efficientnetb0",
            "fine_tune_layers": 5,
            "weights": None
        }
    }
    
    # Fully frozen build
    builder_frozen = EfficientNetBuilder(config_frozen)
    model_frozen = builder_frozen.build()
    trainable_weights_frozen = len(model_frozen.trainable_weights)
    
    # Fine-tuned build
    builder_finetuned = EfficientNetBuilder(config_finetuned)
    model_finetuned = builder_finetuned.build()
    trainable_weights_finetuned = len(model_finetuned.trainable_weights)
    
    # Top 5 layers are un-frozen, meaning there are more trainable weight variables
    assert trainable_weights_finetuned > trainable_weights_frozen


def test_efficientnet_train_e2e(mock_processed_dataset_dir, tmp_path):
    """Verifies end-to-end single-epoch train run and evaluation compatibility using EfficientNetB0."""
    outputs_dir = tmp_path / "outputs"
    
    config = {
        "random_seed": 42,
        "paths": {
            "dataset_root": mock_processed_dataset_dir,
            "outputs_root": str(outputs_dir)
        },
        "training": {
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
        "model": {
            "backbone": "efficientnetb0",
            "fine_tune_layers": 2,
            "weights": None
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
    
    # 1. Train the model
    logger.info("Executing training run with EfficientNetB0 backbone...")
    history = train_model(config)
    
    assert history is not None
    assert "loss" in history.history
    
    best_model_path = os.path.join(str(outputs_dir), "checkpointer", "best_model.keras")
    assert os.path.exists(best_model_path)
    
    # 2. Run model evaluation
    logger.info("Executing evaluation compatibility check on EfficientNet checkpoint...")
    metrics = evaluate_model(
        model_path=best_model_path,
        test_data_dir=mock_processed_dataset_dir,
        config=config
    )
    
    # Verify outputs
    assert metrics is not None
    assert "accuracy" in metrics
    
    eval_dir = os.path.join(str(outputs_dir), "evaluation")
    assert os.path.exists(eval_dir)
    assert os.path.exists(os.path.join(eval_dir, "metrics.json"))
    assert os.path.exists(os.path.join(eval_dir, "confusion_matrix.png"))
