"""MobileNetV2 model implementation for transfer learning."""
from typing import Any, Dict
import tensorflow as tf
from training.models.builder import build_transfer_model

class MobileNetV2Builder:
    """MobileNetV2 transfer learning model builder."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def build(self) -> tf.keras.Model:
        """Builds and compiles MobileNetV2 with custom classification head and frozen backbone."""
        return build_transfer_model("mobilenetv2", self.config)
