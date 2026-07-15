"""Unit tests for Phase 3 - Dataset Preparation and Loading Pipeline."""
import os
import sys
import pytest
import numpy as np
import cv2
import tensorflow as tf

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common.exceptions import DatasetError
from training.dataset_loader import (
    scan_processed_dataset,
    split_groups,
    load_datasets,
    AugmentationPipeline
)


@pytest.fixture
def mock_dataset_dir(tmp_path):
    """Fixture to generate a mock processed dataset directory structure with valid images."""
    dataset_root = tmp_path / "mock_datasets"
    processed_dir = dataset_root / "processed"
    
    # Create real and fake directories
    real_dir = processed_dir / "real"
    fake_dir = processed_dir / "fake"
    
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)
    
    # Generate 5 real videos, 3 frames each
    for i in range(5):
        video_dir = real_dir / f"real_vid_{i}"
        video_dir.mkdir()
        for f in range(3):
            filepath = video_dir / f"frame_{f:04d}.jpg"
            # Write a valid 10x10 black JPEG image
            img = np.zeros((10, 10, 3), dtype=np.uint8)
            cv2.imwrite(str(filepath), img)
            
    # Generate 5 fake videos, 2 frames each
    for i in range(5):
        video_dir = fake_dir / f"fake_vid_{i}"
        video_dir.mkdir()
        for f in range(2):
            filepath = video_dir / f"frame_{f:04d}.jpg"
            img = np.zeros((10, 10, 3), dtype=np.uint8)
            cv2.imwrite(str(filepath), img)
            
    return str(dataset_root)


def test_scan_processed_dataset(mock_dataset_dir):
    """Verifies that scan_processed_dataset correctly identifies and groups files by video folder."""
    real_groups, fake_groups = scan_processed_dataset(mock_dataset_dir)
    
    assert len(real_groups) == 5
    assert len(fake_groups) == 5
    
    # Verify group content
    for vid_name, files in real_groups.items():
        assert len(files) == 3
        assert all(os.path.exists(f) for f in files)
        
    for vid_name, files in fake_groups.items():
        assert len(files) == 2
        assert all(os.path.exists(f) for f in files)


def test_split_groups():
    """Verifies stratified video-level splits respect configurations and reproducible seeds."""
    groups = {f"video_{i}": [f"file_{i}_1", f"file_{i}_2"] for i in range(10)}
    split_ratios = {"train": 0.6, "validation": 0.2, "test": 0.2}
    
    # Check split sizes
    train, val, test = split_groups(groups, split_ratios, seed=42)
    
    # 10 videos total. Splits: 6 train, 2 val, 2 test.
    # Total files: Train = 6 * 2 = 12, Val = 2 * 2 = 4, Test = 2 * 2 = 4.
    assert len(train) == 12
    assert len(val) == 4
    assert len(test) == 4
    
    # Check reproducibility (same seed yields identical splits)
    train_2, val_2, test_2 = split_groups(groups, split_ratios, seed=42)
    assert train == train_2
    assert val == val_2
    assert test == test_2
    
    # Check variability (different seeds yield different splits)
    train_diff, _, _ = split_groups(groups, split_ratios, seed=100)
    assert train != train_diff


def test_load_datasets_success(mock_dataset_dir):
    """Verifies tf.data.Dataset creation, shape mapping, and batching."""
    config = {
        "random_seed": 42,
        "paths": {"dataset_root": mock_dataset_dir},
        "training": {
            "img_height": 32,
            "img_width": 32,
            "batch_size": 4,
            "split_ratios": {"train": 0.6, "validation": 0.2, "test": 0.2}
        },
        "dataset_preparation": {
            "shuffle_buffer_size": 10,
            "cache": "memory",
            "prefetch": True,
            "augmentation": {
                "enabled": True,
                "random_flip_horizontal": True,
                "random_brightness": 0.1
            }
        }
    }
    
    train_ds, val_ds, test_ds = load_datasets(config)
    
    assert isinstance(train_ds, tf.data.Dataset)
    assert isinstance(val_ds, tf.data.Dataset)
    assert isinstance(test_ds, tf.data.Dataset)
    
    # Fetch a batch from training set and verify shape/types
    for x_batch, y_batch in train_ds.take(1):
        assert x_batch.shape == (4, 32, 32, 3)
        assert y_batch.shape == (4,)
        # Check normalization
        assert tf.reduce_max(x_batch) <= 1.0
        assert tf.reduce_min(x_batch) >= 0.0
        break


def test_load_datasets_empty_error():
    """Verifies that loading from an empty directory raises DatasetError."""
    config = {
        "random_seed": 42,
        "paths": {"dataset_root": "non_existent_folder_xyz_123"},
        "training": {
            "img_height": 224,
            "img_width": 224,
            "batch_size": 32
        }
    }
    
    with pytest.raises(DatasetError) as exc_info:
        load_datasets(config)
    assert "No processed face images found" in str(exc_info.value)


def test_fallback_file_level_split(tmp_path):
    """Verifies scanner handles files placed directly in class directory (no video subfolders)."""
    dataset_root = tmp_path / "mock_datasets"
    processed_dir = dataset_root / "processed"
    real_dir = processed_dir / "real"
    real_dir.mkdir(parents=True, exist_ok=True)
    
    # Create image files directly in 'real' directory
    for i in range(5):
        filepath = real_dir / f"direct_frame_{i}.jpg"
        img = np.zeros((10, 10, 3), dtype=np.uint8)
        cv2.imwrite(str(filepath), img)
        
    real_groups, fake_groups = scan_processed_dataset(str(dataset_root))
    
    # Every direct file becomes its own group key
    assert len(real_groups) == 5
    for file_key, file_list in real_groups.items():
        assert len(file_list) == 1
        assert file_list[0] == file_key


def test_augmentation_pipeline():
    """Verifies AugmentationPipeline applies config-driven transforms and keeps values normalized."""
    aug_cfg = {
        "enabled": True,
        "random_flip_horizontal": True,
        "random_flip_vertical": True,
        "random_rotation": 0.1,
        "random_brightness": 0.2,
        "random_contrast": [0.8, 1.2]
    }
    
    pipeline = AugmentationPipeline(aug_cfg, seed=42)
    assert pipeline.enabled is True
    
    dummy_img = tf.ones((32, 32, 3), dtype=tf.float32) * 0.5
    dummy_lbl = tf.constant(1)
    
    aug_img, aug_lbl = pipeline(dummy_img, dummy_lbl)
    
    assert aug_img.shape == (32, 32, 3)
    assert aug_lbl == dummy_lbl
    # Values should still be clipped within bounds
    assert tf.reduce_max(aug_img) <= 1.0
    assert tf.reduce_min(aug_img) >= 0.0
