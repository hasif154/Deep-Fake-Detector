"""Model training orchestrator."""
import os
import json
import random
import logging
from typing import Any, Dict
import numpy as np
import tensorflow as tf
from training.dataset_loader import load_datasets
from training.models.mobilenet import MobileNetV2Builder
from training.models.efficientnet import EfficientNetBuilder
from training.callbacks import get_callbacks
from common.exceptions import DatasetError

logger = logging.getLogger(__name__)

def train_model(config: Dict[str, Any]) -> tf.keras.callbacks.History:
    """Orchestrates dataset loading, model compilation, callbacks configuration, and training loops.
    
    Supports resuming training from the latest checkpoint if configured.
    
    Args:
        config: Combined configuration settings.
        
    Returns:
        tf.keras.callbacks.History: Training execution logs.
        
    Raises:
        ValueError: If model_name in configuration is unsupported.
        DatasetError: If a checkpoint is missing when resume is requested.
    """
    logger.info("Initializing model training workflow...")
    
    # 1. Enforce reproducibility seeds
    random_seed = config.get("random_seed", 42)
    random.seed(random_seed)
    np.random.seed(random_seed)
    tf.random.set_seed(random_seed)
    logger.info(f"Reproducibility random seed set to: {random_seed}")
    
    # 2. Load training and validation datasets
    train_dataset, val_dataset, _ = load_datasets(config)
    
    paths = config.get("paths", {})
    outputs_root = paths.get("outputs_root", "outputs")
    
    train_cfg = config.get("training", {})
    resume = train_cfg.get("resume", False)
    
    initial_epoch = 0
    model = None
    
    # 3. Model initialization (Resume vs Build New)
    if resume:
        checkpoint_dir = os.path.join(outputs_root, "checkpointer")
        checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.keras")
        info_path = os.path.join(checkpoint_dir, "checkpoint_info.json")
        
        if os.path.exists(checkpoint_path) and os.path.exists(info_path):
            logger.info(f"Resume requested. Loading latest checkpoint from: {checkpoint_path}")
            try:
                # Load compiled model state
                model = tf.keras.models.load_model(checkpoint_path)
                
                # Load metadata
                with open(info_path, "r", encoding="utf-8") as f:
                    info = json.load(f)
                initial_epoch = info.get("last_epoch", 0)
                logger.info(f"Successfully loaded checkpoint. Resuming from epoch: {initial_epoch}")
            except Exception as e:
                logger.critical(f"Failed to load resume checkpoint from {checkpoint_path}: {e}")
                raise DatasetError(f"Failed to load resume checkpoint: {e}") from e
        else:
            logger.error(f"Resume checkpoint not found at {checkpoint_path}")
            raise DatasetError(
                f"Cannot resume training: latest checkpoint or info file not found in {checkpoint_dir}. "
                "Ensure that the experiment folder is correct and contains a previous training run."
            )
    else:
        # Instantiate model builder based on configuration
        model_cfg = config.get("model", {})
        backbone = model_cfg.get("backbone", None)
        if backbone is None:
            backbone = train_cfg.get("model_name", "mobilenet")
            
        backbone = backbone.lower()
        if backbone in ["mobilenet", "mobilenetv2"]:
            builder = MobileNetV2Builder(config)
        elif backbone in ["efficientnet", "efficientnetb0"]:
            builder = EfficientNetBuilder(config)
        else:
            raise ValueError(
                f"Unsupported model backbone '{backbone}'. "
                f"Only 'mobilenetv2' and 'efficientnetb0' are supported."
            )
            
        # Build and compile the model from scratch
        model = builder.build()
        initial_epoch = 0
        logger.info("Created and compiled new model from scratch.")
    
    # 4. Fetch training callbacks
    callbacks = get_callbacks(config)
    
    # 5. Fit the model
    epochs = train_cfg.get("epochs", 20)
    batch_size = train_cfg.get("batch_size", 32)
    
    if initial_epoch >= epochs:
        logger.warning(
            f"Current epoch count ({initial_epoch}) meets or exceeds targeted training epochs ({epochs}). "
            "No training will occur. Returning empty history."
        )
        # Return a dummy empty history
        return tf.keras.callbacks.History()
        
    logger.info(f"Starting model fit: epochs={epochs} (starting from epoch {initial_epoch}), batch_size={batch_size}")
    
    try:
        history = model.fit(
            train_dataset,
            validation_data=val_dataset,
            epochs=epochs,
            initial_epoch=initial_epoch,
            callbacks=callbacks,
            verbose=1
        )
    except Exception as e:
        logger.error(f"Error occurred during model fitting: {e}", exc_info=True)
        raise
        
    # 6. Save final model weights
    models_dir = os.path.join(outputs_root, "checkpointer")
    os.makedirs(models_dir, exist_ok=True)
    final_model_path = os.path.join(models_dir, "final_model.keras")
    
    try:
        model.save(final_model_path)
        logger.info(f"Final model successfully saved to: {final_model_path}")
    except Exception as e:
        logger.error(f"Failed to save final model: {e}")
        
    # 7. Save training history as JSON
    try:
        log_dir = os.path.join(outputs_root, "logs")
        os.makedirs(log_dir, exist_ok=True)
        json_history_path = os.path.join(log_dir, "training_history.json")
        
        serializable_history = {}
        for key, val_list in history.history.items():
            serializable_history[key] = [float(v) for v in val_list]
            
        if resume and os.path.exists(json_history_path):
            try:
                with open(json_history_path, "r", encoding="utf-8") as f:
                    existing_history = json.load(f)
                # Merge new history with existing history
                for key, val_list in serializable_history.items():
                    if key in existing_history:
                        existing_history[key].extend(val_list)
                    else:
                        existing_history[key] = val_list
                serializable_history = existing_history
                logger.info("Successfully merged resumed training history into existing JSON log.")
            except Exception as read_err:
                logger.warning(f"Could not load existing history JSON to append ({read_err}). Overwriting.")
                
        with open(json_history_path, "w", encoding="utf-8") as f:
            json.dump(serializable_history, f, indent=4)
        logger.info(f"Training history successfully saved to: {json_history_path}")
    except Exception as e:
        logger.error(f"Failed to save training history JSON: {e}")
        
    logger.info("Model training orchestrator run completed successfully.")
    return history
