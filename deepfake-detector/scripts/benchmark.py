"""Script to orchestrate the comparative benchmarking of all trained model backbones."""
import os
import sys
import logging
from typing import Optional, List, Dict, Any

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common import setup_logging, load_config
from common.exceptions import DatasetError
from training.dataset_loader import load_datasets
from training.benchmark import benchmark_models

logger = logging.getLogger(__name__)


def scan_experiments_for_checkpoints(experiments_dir: str) -> List[Dict[str, Any]]:
    """Scans the experiments folder recursively for trained best model checkpoints.
    
    Args:
        experiments_dir: Absolute path to the experiments directory.
        
    Returns:
        List[Dict[str, Any]]: List of dictionary mappings containing:
            - 'experiment': Experiment folder name (e.g. 'exp_001')
            - 'model_path': Absolute path to the Keras model checkpoint
            - 'backbone': Identified model backbone architecture name
            - 'experiment_dir': Full path to the experiment directory
    """
    logger.info(f"Scanning experiments directory: {experiments_dir}")
    experiments = []
    
    if not os.path.exists(experiments_dir):
        logger.warning(f"Experiments directory '{experiments_dir}' does not exist.")
        return experiments
        
    for item in os.listdir(experiments_dir):
        item_path = os.path.join(experiments_dir, item)
        if os.path.isdir(item_path):
            best_model_path = os.path.join(item_path, "checkpointer", "best_model.keras")
            if os.path.exists(best_model_path):
                # 1. Resolve model backbone name
                backbone = "unknown"
                snapshot_yaml_path = os.path.join(item_path, "config_snapshot", "training.yaml")
                
                # Try loading from the snapshot training config first
                if os.path.exists(snapshot_yaml_path):
                    try:
                        import yaml
                        with open(snapshot_yaml_path, "r", encoding="utf-8") as f:
                            snap_cfg = yaml.safe_load(f) or {}
                        backbone = snap_cfg.get("model", {}).get("backbone")
                        if not backbone:
                            backbone = snap_cfg.get("training", {}).get("model_name")
                    except Exception as err:
                        logger.warning(f"Could not parse snapshot YAML for {item}: {err}")
                
                # If unknown, try inspecting the keras model name (load model name metadata)
                if backbone == "unknown" or not backbone:
                    try:
                        import tensorflow as tf
                        temp_model = tf.keras.models.load_model(best_model_path, compile=False)
                        if "mobilenet" in temp_model.name.lower():
                            backbone = "mobilenetv2"
                        elif "efficientnet" in temp_model.name.lower():
                            backbone = "efficientnetb0"
                        else:
                            backbone = temp_model.name
                    except Exception as inspect_err:
                        logger.warning(f"Could not inspect Keras model file for backbone detection: {inspect_err}")
                        
                if not backbone:
                    backbone = "unknown"
                    
                experiments.append({
                    "experiment": item,
                    "model_path": os.path.abspath(best_model_path),
                    "backbone": backbone.lower(),
                    "experiment_dir": os.path.abspath(item_path)
                })
                logger.info(f"Found checkpoint for backbone '{backbone}' in: {item}")
                
    # Sort experiments by name (exp_001, exp_002, ...)
    experiments.sort(key=lambda x: x["experiment"])
    return experiments


def run_benchmark(
    config_dir: str = "config",
    dataset_root: Optional[str] = None,
    experiments_dir: Optional[str] = None
) -> None:
    """Invokes the comparative benchmarking process.
    
    Args:
        config_dir: Path to configuration directory.
        dataset_root: Path to processed face crops dataset.
        experiments_dir: Path to experiments directory.
    """
    abs_config_dir = os.path.abspath(config_dir)
    setup_logging(os.path.join(abs_config_dir, "logging.yaml"))
    
    logger.info("Initializing Comparative Benchmarking Framework...")
    
    config = load_config(abs_config_dir)
    
    # 1. Resolve dataset root directory
    if dataset_root:
        dataset_root = os.path.abspath(dataset_root)
        if "paths" not in config:
            config["paths"] = {}
        config["paths"]["dataset_root"] = dataset_root
    else:
        dataset_root = os.path.abspath(config.get("paths", {}).get("dataset_root", "datasets"))
        
    # 2. Resolve experiments scanning directory
    if not experiments_dir:
        experiments_dir = os.path.normpath(os.path.join(project_root, "experiments"))
    else:
        experiments_dir = os.path.abspath(experiments_dir)
        
    # Scan checkpoints
    checkpoints = scan_experiments_for_checkpoints(experiments_dir)
    if not checkpoints:
        logger.error("No model checkpoints (best_model.keras) were found under the experiments folder. "
                     "Please run model training before running the benchmarking tool.")
        raise DatasetError("No trained models found to benchmark. Run train first.")
        
    # 3. Load the test dataset (evaluation uses held-out test split)
    logger.info(f"Loading test split from dataset root: {dataset_root}")
    try:
        _, _, test_dataset = load_datasets(config)
    except Exception as e:
        logger.critical(f"Failed to load dataset: {e}")
        raise DatasetError(f"Failed to initialize evaluation dataset loaders: {e}") from e
        
    # 4. Trigger core benchmarking engine
    benchmark_models(
        checkpoints=checkpoints,
        test_dataset=test_dataset,
        config=config
    )


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run comparative model benchmarks.")
    parser.add_argument(
        "--config-dir", 
        type=str, 
        default="config", 
        help="Path to configuration directory split yaml files."
    )
    parser.add_argument(
        "--dataset-root", 
        type=str, 
        default=None, 
        help="Path to dataset root directory."
    )
    parser.add_argument(
        "--experiments-dir", 
        type=str, 
        default=None, 
        help="Path to experiments directory containing models."
    )
    args = parser.parse_args()
    
    try:
        run_benchmark(
            config_dir=args.config_dir,
            dataset_root=args.dataset_root,
            experiments_dir=args.experiments_dir
        )
    except Exception:
        sys.exit(1)
