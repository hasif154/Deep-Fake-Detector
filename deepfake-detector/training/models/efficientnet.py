"""EfficientNet model implementation for transfer learning."""
from typing import Any, Dict
import tensorflow as tf
from training.models.builder import build_transfer_model

class EfficientNetBuilder:
    """EfficientNet transfer learning model builder."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config

    def build(self) -> tf.keras.Model:
        """Builds and compiles EfficientNetB0 with custom classification head and frozen backbone."""
        return build_transfer_model("efficientnetb0", self.config)
