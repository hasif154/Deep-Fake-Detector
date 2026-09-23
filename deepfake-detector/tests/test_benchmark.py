"""Unit tests for Phase 6.5 - Comparative Benchmark Framework."""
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

from scripts.benchmark import run_benchmark, scan_experiments_for_checkpoints
from training.trainer import train_model
from common.exceptions import DatasetError


@pytest.fixture
def mock_dataset_fixture(tmp_path):
    """Fixture to generate a temporary mock processed dataset structure."""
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


def test_scan_experiments_for_checkpoints_empty():
    """Verifies that scanning an empty or missing directory returns empty list."""
    assert scan_experiments_for_checkpoints("non_existing_dir_path") == []


def test_benchmark_framework_e2e(mock_dataset_fixture, tmp_path, monkeypatch):
    """Trains mock MobileNetV2 and EfficientNetB0 models and runs benchmarking comparative framework."""
    monkeypatch.setattr("scripts.benchmark.project_root", str(tmp_path))
    
    # 1. Create shared workspace output and configurations dirs
    experiments_dir = tmp_path / "experiments"
    experiments_dir.mkdir()
    
    outputs_dir = tmp_path / "outputs"
    
    base_config = {
        "random_seed": 42,
        "paths": {
            "dataset_root": mock_dataset_fixture,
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
        "dataset_preparation": {
            "shuffle_buffer_size": 5,
            "cache": "memory",
            "prefetch": True,
            "augmentation": {
                "enabled": False
            }
        }
    }
    
    # 2. Train exp_001 with MobileNetV2
    logger.info("Training MobileNetV2 for benchmarking...")
    config_mob = base_config.copy()
    config_mob["paths"] = base_config["paths"].copy()
    config_mob["paths"]["outputs_root"] = os.path.join(str(experiments_dir), "exp_001")
    config_mob["model"] = {
        "backbone": "mobilenetv2",
        "fine_tune_layers": 0,
        "weights": None
    }
    train_model(config_mob)
    
    # Create configuration snapshots mimicking actual script executions
    snap_mob_dir = experiments_dir / "exp_001" / "config_snapshot"
    os.makedirs(snap_mob_dir, exist_ok=True)
    with open(snap_mob_dir / "training.yaml", "w", encoding="utf-8") as f:
        # Write config YAML file
        import yaml
        yaml.dump(config_mob, f)
        
    # 3. Train exp_002 with EfficientNetB0
    logger.info("Training EfficientNetB0 for benchmarking...")
    config_eff = base_config.copy()
    config_eff["paths"] = base_config["paths"].copy()
    config_eff["paths"]["outputs_root"] = os.path.join(str(experiments_dir), "exp_002")
    config_eff["model"] = {
        "backbone": "efficientnetb0",
        "fine_tune_layers": 0,
        "weights": None
    }
    train_model(config_eff)
    
    # Create config snapshot for EfficientNet
    snap_eff_dir = experiments_dir / "exp_002" / "config_snapshot"
    os.makedirs(snap_eff_dir, exist_ok=True)
    with open(snap_eff_dir / "training.yaml", "w", encoding="utf-8") as f:
        yaml.dump(config_eff, f)
        
    # Verify scan finds checkpoints
    checkpoints = scan_experiments_for_checkpoints(str(experiments_dir))
    assert len(checkpoints) == 2
    assert checkpoints[0]["backbone"] == "mobilenetv2"
    assert checkpoints[1]["backbone"] == "efficientnetb0"
    
    # 4. Execute Benchmark script
    logger.info("Running comparative benchmark execution...")
    
    # Create a config directory mock structure to pass run_benchmark
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    
    # Write logging yaml to let run_benchmark load logging
    logging_yaml = """
version: 1
disable_existing_loggers: False
formatters:
  standard: {format: "%(asctime)s [%(levelname)s] %(name)s: %(message)s"}
handlers:
  console: {class: "logging.StreamHandler", formatter: "standard", level: "INFO"}
root: {level: "INFO", handlers: ["console"]}
"""
    dataset_yaml = f"""
preprocessing:
  supported_extensions: [".jpg"]
dataset_preparation:
  shuffle_buffer_size: 5
  cache: "memory"
  prefetch: true
  augmentation: {{enabled: false}}
"""
    config_yaml = f"""
experiment_name: "test_run"
random_seed: 42
paths:
  dataset_root: "{mock_dataset_fixture.replace(os.sep, '/')}"
  models_root: "models"
  outputs_root: "{str(outputs_dir).replace(os.sep, '/')}"
"""
    training_yaml = """
training:
  evaluation: {threshold: 0.5, batch_size: 2}
"""
    with open(config_dir / "logging.yaml", "w") as f:
        f.write(logging_yaml)
    with open(config_dir / "dataset.yaml", "w") as f:
        f.write(dataset_yaml)
    with open(config_dir / "config.yaml", "w") as f:
        f.write(config_yaml)
    with open(config_dir / "training.yaml", "w") as f:
        f.write(training_yaml)
    with open(config_dir / "inference.yaml", "w") as f:
        f.write("inference:\n  model_path: 'models/final_model.keras'\n")
        
    # Execute benchmarks
    run_benchmark(
        config_dir=str(config_dir),
        dataset_root=mock_dataset_fixture,
        experiments_dir=str(experiments_dir)
    )
    
    # 5. Verify benchmark outputs are generated
    bench_out_dir = outputs_dir / "benchmark"
    assert os.path.exists(bench_out_dir)
    
    # Check reports
    assert os.path.exists(bench_out_dir / "benchmark_results.csv")
    assert os.path.exists(bench_out_dir / "benchmark_results.json")
    assert os.path.exists(bench_out_dir / "benchmark_results.md")
    
    # Verify report records contains 2 models
    with open(bench_out_dir / "benchmark_results.json", "r") as f:
        bench_json = json.load(f)
    assert len(bench_json) == 2
    assert bench_json[0]["backbone"] == "mobilenetv2"
    assert bench_json[1]["backbone"] == "efficientnetb0"
    
    # Check CSV loaded by pandas
    bench_csv = pd.read_csv(bench_out_dir / "benchmark_results.csv")
    assert len(bench_csv) == 2
    assert "latency_ms" in bench_csv.columns
    assert "parameters" in bench_csv.columns
    
    # Check all 4 comparison plots
    expected_plots = [
        "metric_comparison.png",
        "latency_comparison.png",
        "model_complexity_comparison.png",
        "speed_accuracy_tradeoff.png"
    ]
    for plot_name in expected_plots:
        plot_path = os.path.join(str(bench_out_dir), plot_name)
        assert os.path.exists(plot_path), f"Benchmark plot '{plot_name}' was not created."


def test_run_benchmark_empty_raises(tmp_path):
    """Verifies that executing run_benchmark with no experiments raises a DatasetError."""
    # Setup configuration mocks
    config_dir = tmp_path / "config"
    config_dir.mkdir()
    
    logging_yaml = """
version: 1
disable_existing_loggers: False
formatters:
  standard: {format: "%(asctime)s [%(levelname)s] %(name)s: %(message)s"}
handlers:
  console: {class: "logging.StreamHandler", formatter: "standard", level: "INFO"}
root: {level: "INFO", handlers: ["console"]}
"""
    dataset_yaml = """
preprocessing:
  supported_extensions: [".jpg"]
dataset_preparation:
  shuffle_buffer_size: 5
  cache: "memory"
  prefetch: true
  augmentation: {enabled: false}
"""
    config_yaml = f"""
experiment_name: "test_run"
random_seed: 42
paths:
  dataset_root: "{str(tmp_path / 'mock_datasets').replace(os.sep, '/')}"
  models_root: "models"
  outputs_root: "{str(tmp_path / 'outputs').replace(os.sep, '/')}"
"""
    training_yaml = """
training:
  evaluation: {threshold: 0.5, batch_size: 2}
"""
    with open(config_dir / "logging.yaml", "w") as f:
        f.write(logging_yaml)
    with open(config_dir / "dataset.yaml", "w") as f:
        f.write(dataset_yaml)
    with open(config_dir / "config.yaml", "w") as f:
        f.write(config_yaml)
    with open(config_dir / "training.yaml", "w") as f:
        f.write(training_yaml)
    with open(config_dir / "inference.yaml", "w") as f:
        f.write("inference:\n  model_path: 'models/final_model.keras'\n")
        
    empty_exp_dir = tmp_path / "experiments_empty"
    empty_exp_dir.mkdir()
    
    with pytest.raises(DatasetError) as exc_info:
        run_benchmark(
            config_dir=str(config_dir),
            dataset_root=str(tmp_path / 'mock_datasets'),
            experiments_dir=str(empty_exp_dir)
        )
    assert "No trained models found to benchmark" in str(exc_info.value)
