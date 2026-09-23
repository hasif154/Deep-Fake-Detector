"""Transfer learning model builder supporting MobileNetV2 and EfficientNetB0."""
import logging
from typing import Any, Dict
import tensorflow as tf

logger = logging.getLogger(__name__)

BACKBONES = {
    "mobilenet": (tf.keras.applications.MobileNetV2, "MobileNetV2_Transfer"),
    "mobilenetv2": (tf.keras.applications.MobileNetV2, "MobileNetV2_Transfer"),
    "efficientnet": (tf.keras.applications.EfficientNetB0, "EfficientNetB0_Transfer"),
    "efficientnetb0": (tf.keras.applications.EfficientNetB0, "EfficientNetB0_Transfer"),
}

def build_transfer_model(backbone: str, config: Dict[str, Any]) -> tf.keras.Model:
    """Builds and compiles a transfer learning model with custom head and frozen/fine-tuned backbone."""
    backbone_key = backbone.lower()
    if backbone_key not in BACKBONES:
        raise ValueError(
            f"Unsupported model backbone '{backbone}'. "
            f"Only 'mobilenetv2' and 'efficientnetb0' are supported."
        )
    
    app_fn, model_name = BACKBONES[backbone_key]
    logger.info(f"Building {model_name} transfer learning model...")
    
    train_cfg = config.get("training", {})
    model_cfg = config.get("model", {})
    
    img_height = train_cfg.get("img_height", 224)
    img_width = train_cfg.get("img_width", 224)
    img_channels = train_cfg.get("img_channels", 3)
    lr = train_cfg.get("learning_rate", 0.0001)
    random_seed = config.get("random_seed", 42)
    
    input_shape = (img_height, img_width, img_channels)
    inputs = tf.keras.Input(shape=input_shape)
    
    weights = model_cfg.get("weights", train_cfg.get("weights", "imagenet"))
    if isinstance(weights, str) and weights.lower() == "none":
        weights = None
        
    base_model = app_fn(
        input_shape=input_shape,
        include_top=False,
        weights=weights
    )
    
    fine_tune_layers = model_cfg.get("fine_tune_layers", 0)
    if fine_tune_layers > 0:
        base_model.trainable = True
        freeze_limit = len(base_model.layers) - fine_tune_layers
        for i, layer in enumerate(base_model.layers):
            layer.trainable = i >= freeze_limit
        logger.info(f"Fine-tuning enabled: unfreezing top {fine_tune_layers} layers of backbone.")
    else:
        base_model.trainable = False
        logger.info(f"Transfer learning mode: {backbone} backbone is fully frozen.")
        
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    
    head_cfg = train_cfg.get("head", {})
    dense_units = head_cfg.get("dense_units", None)
    if dense_units is not None:
        x = tf.keras.layers.Dense(dense_units, activation="relu")(x)
        
    dropout_rate = head_cfg.get("dropout_rate", 0.5)
    if dropout_rate > 0.0:
        x = tf.keras.layers.Dropout(dropout_rate, seed=random_seed)(x)
        
    outputs = tf.keras.layers.Dense(1, activation="sigmoid")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=model_name)
    
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=[
            tf.keras.metrics.BinaryAccuracy(name="accuracy"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
            tf.keras.metrics.AUC(name="auc"),
        ],
    )
    
    logger.info(
        f"Model compiled successfully. Trainable params: {len(model.trainable_weights)}, "
        f"Total params: {model.count_params()}"
    )
    return model
