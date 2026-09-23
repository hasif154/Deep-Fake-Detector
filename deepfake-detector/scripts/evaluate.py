"""Script for executing the model evaluation process."""
import os
import sys
import logging
from typing import Optional

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common import setup_logging, load_config
from common.exceptions import DatasetError
from training.evaluate import evaluate_model

logger = logging.getLogger(__name__)


def find_latest_best_model_path() -> Optional[str]:
    """Scans experiments/ and returns the path to the best_model.keras in the most recently modified run folder.
    
    Returns:
        Optional[str]: Path to the best model checkpoint, or None if no experiment run matches.
    """
    experiments_dir = os.path.join(project_root, "experiments")
    if not os.path.exists(experiments_dir):
        return None
        
    latest_path = None
    latest_mtime = 0.0
    
    for item in os.listdir(experiments_dir):
        item_path = os.path.join(experiments_dir, item)
        if os.path.isdir(item_path):
            best_model_file = os.path.join(item_path, "checkpointer", "best_model.keras")
            if os.path.exists(best_model_file):
                mtime = os.path.getmtime(best_model_file)
                if mtime > latest_mtime:
                    latest_mtime = mtime
                    latest_path = best_model_file
                    
    return latest_path


def run_evaluation(
    model_path: Optional[str] = None,
    dataset_root: Optional[str] = None,
    config_dir: str = "config"
) -> None:
    """Invokes the model evaluation process.
    
    Args:
        model_path: Path to saved model file.
        dataset_root: Path to the processed face crops dataset.
        config_dir: Path to config folder.
    """
    abs_config_dir = os.path.abspath(config_dir)
    setup_logging(os.path.join(abs_config_dir, "logging.yaml"))
    
    logger.info("Initializing model evaluation workflow...")
    
    # Load configuration
    config = load_config(abs_config_dir)
    
    # 1. Resolve model path automatically if not provided
    if not model_path:
        logger.info("No model path specified. Scanning for the latest experiment checkpoint...")
        latest_best = find_latest_best_model_path()
        if latest_best:
            model_path = latest_best
            logger.info(f"Automatically selected latest best model: {model_path}")
        else:
            default_path = os.path.join(project_root, "outputs", "checkpointer", "best_model.keras")
            logger.warning(f"No experiment directories found. Falling back to default: {default_path}")
            model_path = default_path
            
    # Resolve absolute path to model
    model_path = os.path.abspath(model_path)
    if not os.path.exists(model_path):
        raise DatasetError(f"Target model checkpoint does not exist: {model_path}")
        
    # 2. Resolve dataset root path
    if dataset_root:
        dataset_root = os.path.abspath(dataset_root)
        if "paths" not in config:
            config["paths"] = {}
        config["paths"]["dataset_root"] = dataset_root
        logger.info(f"Dataset root overridden via CLI: {dataset_root}")
    else:
        dataset_root = os.path.abspath(config.get("paths", {}).get("dataset_root", "datasets"))
        
    # If the user passed an experiment directory for the model, we want to align the outputs directory with it.
    # We can infer outputs_root from the parent of the checkpointer directory if model is under experiments
    model_dir = os.path.dirname(model_path) # e.g. experiments/exp_001/checkpointer
    if os.path.basename(model_dir) == "checkpointer":
        exp_root = os.path.dirname(model_dir) # e.g. experiments/exp_001
        if "paths" not in config:
            config["paths"] = {}
        config["paths"]["outputs_root"] = exp_root
        logger.info(f"Redirecting evaluation reports outputs to experiment directory: {exp_root}")
        
    # Trigger model evaluation
    evaluate_model(model_path=model_path, test_data_dir=dataset_root, config=config)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluate deepfake detection transfer learning model.")
    parser.add_argument(
        "--model-path", 
        type=str, 
        default=None, 
        help="Path to saved model checkpoint. If omitted, uses the latest best model in experiments."
    )
    parser.add_argument(
        "--dataset-root", 
        type=str, 
        default=None, 
        help="Path to dataset root folder."
    )
    parser.add_argument(
        "--config-dir", 
        type=str, 
        default="config", 
        help="Path to configuration directory containing split yaml files."
    )
    args = parser.parse_args()
    
    try:
        run_evaluation(
            model_path=args.model_path,
            dataset_root=args.dataset_root,
            config_dir=args.config_dir
        )
    except Exception:
        sys.exit(1)
