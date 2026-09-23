"""Script for executing the training process and managing experiment runs."""
import os
import sys
import shutil
import logging
from typing import Dict, Any
from common.exceptions import DatasetError

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common import setup_logging, load_config
from training.trainer import train_model

logger = logging.getLogger(__name__)


def get_next_experiment_dir() -> str:
    """Finds the next auto-incrementing experiment directory name under experiments/."""
    experiments_dir = os.path.join(project_root, "experiments")
    os.makedirs(experiments_dir, exist_ok=True)
    
    max_id = 0
    for item in os.listdir(experiments_dir):
        item_path = os.path.join(experiments_dir, item)
        if os.path.isdir(item_path) and item.startswith("exp_"):
            try:
                exp_id = int(item[4:])
                if exp_id > max_id:
                    max_id = exp_id
            except ValueError:
                continue
                
    next_id = max_id + 1
    return os.path.normpath(os.path.join(experiments_dir, f"exp_{next_id:03d}"))


def find_latest_checkpoint_dir() -> str:
    """Scans experiments/ and returns the path to the most recently modified run folder containing a checkpoint."""
    experiments_dir = os.path.join(project_root, "experiments")
    if not os.path.exists(experiments_dir):
        raise DatasetError("No experiments directory found to resume from.")
        
    latest_dir = None
    latest_mtime = 0.0
    
    for item in os.listdir(experiments_dir):
        item_path = os.path.join(experiments_dir, item)
        if os.path.isdir(item_path):
            info_path = os.path.join(item_path, "checkpointer", "checkpoint_info.json")
            if os.path.exists(info_path):
                mtime = os.path.getmtime(info_path)
                if mtime > latest_mtime:
                    latest_mtime = mtime
                    latest_dir = item_path
                    
    if latest_dir is None:
        raise DatasetError("No run with a valid resume checkpoint (checkpoint_info.json) was found in the experiments directory.")
        
    return latest_dir


def copy_configuration_files(config_dir: str, target_dir: str) -> None:
    """Copies all yaml configuration files to the snapshot directory."""
    os.makedirs(target_dir, exist_ok=True)
    for filename in os.listdir(config_dir):
        if filename.endswith(".yaml"):
            shutil.copy(
                os.path.join(config_dir, filename),
                os.path.normpath(os.path.join(target_dir, filename))
            )


def run_training(config_dir: str = "config") -> None:
    """Orchestrates experiment runs, directory allocations, configuration backups, and launches training.
    
    Args:
        config_dir: Path to the active configuration files.
    """
    abs_config_dir = os.path.abspath(config_dir)
    
    # 1. Setup default system loggers using active config
    setup_logging(os.path.join(abs_config_dir, "logging.yaml"))
    logger.info("Initializing run and resolving experiment directories...")
    
    # Load input configuration
    config = load_config(abs_config_dir)
    train_cfg = config.get("training", {})
    resume = train_cfg.get("resume", False)
    
    # 2. Resolve or create experiment folder
    if resume:
        resume_exp = train_cfg.get("resume_experiment", None)
        if resume_exp:
            exp_dir = os.path.normpath(os.path.join(project_root, "experiments", resume_exp))
            if not os.path.exists(exp_dir):
                raise DatasetError(f"Explicit resume experiment directory not found: {exp_dir}")
        else:
            exp_dir = find_latest_checkpoint_dir()
            
        logger.info(f"Resuming training run inside experiment folder: {exp_dir}")
        
        # Load snapshot configuration to preserve hyperparameters, merging current training updates
        snapshot_config_dir = os.path.join(exp_dir, "config_snapshot")
        if os.path.exists(snapshot_config_dir):
            try:
                snapshot_config = load_config(snapshot_config_dir)
                # Merge current training configs to support epochs extension or weights overrides during resume
                snapshot_config["training"].update(config["training"])
                config = snapshot_config
                logger.info("Successfully loaded configuration snapshot from experiment directory.")
            except Exception as e:
                logger.warning(f"Could not load configuration snapshot from {snapshot_config_dir} ({e}). Using active config.")
        
    else:
        exp_dir = get_next_experiment_dir()
        logger.info(f"Allocating new experiment run directory: {exp_dir}")
        
        # Create directories
        os.makedirs(os.path.join(exp_dir, "config_snapshot"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "checkpointer"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "logs"), exist_ok=True)
        
        # Copy configuration files snapshot
        copy_configuration_files(abs_config_dir, os.path.join(exp_dir, "config_snapshot"))
        
    # Redirect output paths to the resolved experiment folder
    if "paths" not in config:
        config["paths"] = {}
    config["paths"]["outputs_root"] = exp_dir
    config["training"]["resume"] = resume
    
    # 3. Setup local experiment file logging handler
    try:
        log_file_path = os.path.join(exp_dir, "logs", "deepfake_detector.log")
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        logging.getLogger().addHandler(file_handler)
        logger.info(f"Local file logging handler successfully registered to: {log_file_path}")
    except Exception as e:
        logger.warning(f"Could not initialize local file log handler in experiment folder: {e}")
        
    # 4. Trigger training run
    train_model(config)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run deepfake detection training pipeline.")
    parser.add_argument(
        "--config-dir", 
        type=str, 
        default="config", 
        help="Path to configuration directory containing split yaml files."
    )
    args = parser.parse_args()
    
    try:
        run_training(config_dir=args.config_dir)
    except Exception:
        sys.exit(1)
