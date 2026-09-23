"""Callbacks configuration for model training."""
import os
import json
import logging
from typing import Any, Dict, List
import tensorflow as tf

logger = logging.getLogger(__name__)


class CheckpointManagerCallback(tf.keras.callbacks.Callback):
    """Custom Keras callback to save latest checkpoint and metadata at the end of each epoch.
    
    This ensures we have a resume-ready checkpoint separate from the best-performing model checkpoint.
    """
    
    def __init__(self, checkpoint_dir: str):
        """Initializes the checkpoint manager callback.
        
        Args:
            checkpoint_dir: Directory where the checkpoint file and metadata json will be saved.
        """
        super().__init__()
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.keras")
        self.info_path = os.path.join(checkpoint_dir, "checkpoint_info.json")
        
    def on_epoch_end(self, epoch: int, logs: Dict[str, Any] = None):
        """Saves model and metadata at the end of the epoch."""
        try:
            # Create checkpoint directory if it does not exist
            os.makedirs(self.checkpoint_dir, exist_ok=True)
            
            # Save the latest model state
            self.model.save(self.checkpoint_path)
            
            # Prepare metadata containing the last completed epoch (1-indexed) and metric logs
            info = {
                "last_epoch": epoch + 1,
                "logs": {k: float(v) for k, v in logs.items()} if logs else {}
            }
            
            with open(self.info_path, "w", encoding="utf-8") as f:
                json.dump(info, f, indent=4)
                
            logger.info(f"Epoch {epoch + 1}: saved latest resume checkpoint to {self.checkpoint_path}")
        except Exception as e:
            logger.error(f"Failed to save latest checkpoint in CheckpointManagerCallback: {e}")


def get_callbacks(config: Dict[str, Any]) -> List[tf.keras.callbacks.Callback]:
    """Prepares and returns a list of configured Keras callbacks for model training.
    
    Callbacks configured:
        - ModelCheckpoint: Saves the best model weights based on validation loss.
        - CheckpointManagerCallback: Custom callback saving the latest state at every epoch.
        - EarlyStopping: Halts training if validation metrics stop improving.
        - ReduceLROnPlateau: Scales down learning rate on validation metric plateau.
        - CSVLogger: Outputs raw training logs to CSV file (appends if resuming).
        - TensorBoard: Writes TensorBoard logs.
        
    Args:
        config: Combined system configuration.
        
    Returns:
        List[tf.keras.callbacks.Callback]: List of Keras callbacks.
    """
    logger.info("Configuring Keras training callbacks...")
    callbacks: List[tf.keras.callbacks.Callback] = []
    
    paths = config.get("paths", {})
    outputs_root = paths.get("outputs_root", "outputs")
    
    train_cfg = config.get("training", {})
    resume = train_cfg.get("resume", False)
    
    # 1. Model Checkpoint Callback (Saves the best validation model)
    checkpoint_cfg = train_cfg.get("model_checkpoint", {})
    if checkpoint_cfg.get("enabled", True):
        checkpoint_dir = os.path.join(outputs_root, "checkpointer")
        os.makedirs(checkpoint_dir, exist_ok=True)
        best_model_path = os.path.join(checkpoint_dir, "best_model.keras")
        
        callbacks.append(tf.keras.callbacks.ModelCheckpoint(
            filepath=best_model_path,
            monitor=checkpoint_cfg.get("monitor", "val_loss"),
            save_best_only=checkpoint_cfg.get("save_best_only", True),
            mode=checkpoint_cfg.get("mode", "min"),
            verbose=1
        ))
        logger.info(f"ModelCheckpoint callback enabled. Saving best model to: {best_model_path}")
        
    # 2. Checkpoint Manager Callback (Saves the latest model for resuming)
    checkpoint_dir = os.path.join(outputs_root, "checkpointer")
    callbacks.append(CheckpointManagerCallback(checkpoint_dir))
    logger.info(f"CheckpointManagerCallback registered. Saving latest state to: {checkpoint_dir}")
        
    # 3. Early Stopping Callback
    early_stopping_cfg = train_cfg.get("early_stopping", {})
    if early_stopping_cfg.get("enabled", True):
        callbacks.append(tf.keras.callbacks.EarlyStopping(
            monitor=early_stopping_cfg.get("monitor", "val_loss"),
            patience=early_stopping_cfg.get("patience", 5),
            mode=early_stopping_cfg.get("mode", "min"),
            restore_best_weights=True,
            verbose=1
        ))
        logger.info("EarlyStopping callback enabled.")
        
    # 4. Reduce Learning Rate on Plateau Callback
    reduce_lr_cfg = train_cfg.get("reduce_lr", {})
    if reduce_lr_cfg.get("enabled", True):
        callbacks.append(tf.keras.callbacks.ReduceLROnPlateau(
            monitor=reduce_lr_cfg.get("monitor", "val_loss"),
            factor=reduce_lr_cfg.get("factor", 0.2),
            patience=reduce_lr_cfg.get("patience", 3),
            min_lr=reduce_lr_cfg.get("min_lr", 0.000001),
            mode=reduce_lr_cfg.get("mode", "min"),
            verbose=1
        ))
        logger.info("ReduceLROnPlateau callback enabled.")
        
    # 5. CSV Logger Callback (Appends logs if resuming training)
    csv_logger_cfg = train_cfg.get("csv_logger", {})
    if csv_logger_cfg.get("enabled", True):
        log_dir = os.path.join(outputs_root, "logs")
        os.makedirs(log_dir, exist_ok=True)
        csv_path = os.path.join(log_dir, "training_history.csv")
        
        callbacks.append(tf.keras.callbacks.CSVLogger(
            filename=csv_path,
            separator=",",
            append=resume
        ))
        logger.info(f"CSVLogger callback enabled. Logging to: {csv_path} (append={resume})")
        
    # 6. TensorBoard Callback
    tensorboard_cfg = train_cfg.get("tensorboard", {})
    if tensorboard_cfg.get("enabled", True):
        try:
            tb_log_dir = os.path.join(outputs_root, "logs", "tensorboard")
            os.makedirs(tb_log_dir, exist_ok=True)
            
            callbacks.append(tf.keras.callbacks.TensorBoard(
                log_dir=tb_log_dir,
                histogram_freq=0,
                write_graph=True
            ))
            logger.info(f"TensorBoard callback enabled. Logs saved to: {tb_log_dir}")
        except Exception as tb_err:
            logger.warning(
                f"Failed to initialize TensorBoard callback (possibly due to missing packages or package conflicts): {tb_err}. "
                "Bypassing TensorBoard logging."
            )
        
    return callbacks
