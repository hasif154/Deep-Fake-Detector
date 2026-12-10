"""Dedicated EfficientNetB0 audio deepfake model builder for Mel-spectrogram inputs."""
import logging
from typing import Any, Dict, Optional
import tensorflow as tf

logger = logging.getLogger(__name__)

_UNSET = object()


def _normalize_weights_arg(weights: Any) -> Optional[str]:
    """Normalizes string/boolean weight specifications to Keras-compatible values."""
    if weights is None or weights is False:
        return None
    if isinstance(weights, str) and weights.strip().lower() in {"none", "null", ""}:
        return None
    return str(weights)


class AudioEfficientNetBuilder:
    """Dedicated audio spectrogram classifier built on EfficientNetB0.

    Applies a built-in Keras stem adapter (``BatchNormalization`` followed by
    ``Rescaling(scale=58.0, offset=115.0)``) before ``EfficientNetB0`` so
    per-channel z-scored Mel-spectrogram inputs are mapped cleanly into the
    backbone's expected ``[0, 255]`` input range without losing negative values.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None, weights: Any = _UNSET) -> None:
        self.config: Dict[str, Any] = config if isinstance(config, dict) else {}
        self._weights_override = weights

    def build(self) -> tf.keras.Model:
        """Builds and compiles the ``EfficientNetB0_Audio`` Keras model."""
        audio_cfg = self.config.get("audio", {})
        train_cfg = self.config.get("training", {})
        model_cfg = self.config.get("model", {})
        audio_model_cfg = self.config.get("audio_model", {})

        target_height = int(audio_cfg.get("target_height", 224))
        target_width = int(audio_cfg.get("target_width", 224))
        channels = int(audio_cfg.get("channels", 3))
        input_shape = (target_height, target_width, channels)

        if self._weights_override is not _UNSET:
            raw_weights = self._weights_override
        else:
            raw_weights = audio_model_cfg.get(
                "weights",
                model_cfg.get("weights", train_cfg.get("weights", "imagenet")),
            )
        weights = _normalize_weights_arg(raw_weights)

        fine_tune_layers = int(
            audio_model_cfg.get(
                "fine_tune_layers",
                model_cfg.get("fine_tune_layers", train_cfg.get("fine_tune_layers", 0)),
            )
        )
        learning_rate = float(
            audio_model_cfg.get("learning_rate", train_cfg.get("learning_rate", 1e-4))
        )
        random_seed = int(self.config.get("random_seed", 42))

        head_cfg = audio_model_cfg.get("head", train_cfg.get("head", {})) or {}
        dense_units = head_cfg.get("dense_units", None)
        dropout_rate = float(head_cfg.get("dropout_rate", 0.5))

        logger.info(
            "Building EfficientNetB0_Audio (input_shape=%s, weights=%s, fine_tune_layers=%d)...",
            input_shape,
            weights,
            fine_tune_layers,
        )

        inputs = tf.keras.Input(
            shape=input_shape,
            dtype="float32",
            name="audio_spectrogram_input",
        )
        # Dedicated audio stem adapter: adapt z-scored spectrograms to [0, 255]
        # before EfficientNetB0's internal Rescaling(1/255) + ImageNet Normalization.
        x = tf.keras.layers.BatchNormalization(name="audio_spectrogram_bn")(inputs)
        x = tf.keras.layers.Rescaling(
            scale=58.0,
            offset=115.0,
            name="audio_to_backbone_scale",
        )(x)

        base_model = tf.keras.applications.EfficientNetB0(
            include_top=False,
            weights=weights,
            input_shape=input_shape,
        )

        if fine_tune_layers > 0:
            base_model.trainable = True
            freeze_limit = max(0, len(base_model.layers) - fine_tune_layers)
            for idx, layer in enumerate(base_model.layers):
                layer.trainable = idx >= freeze_limit
            logger.info(
                "Audio fine-tuning enabled: unfrozen top %d/%d EfficientNetB0 layers.",
                min(fine_tune_layers, len(base_model.layers)),
                len(base_model.layers),
            )
        else:
            base_model.trainable = False
            logger.info("Audio transfer learning mode: EfficientNetB0 backbone is frozen.")

        x = base_model(x, training=False)
        x = tf.keras.layers.GlobalAveragePooling2D(name="audio_global_pool")(x)

        if dense_units is not None and int(dense_units) > 0:
            x = tf.keras.layers.Dense(
                int(dense_units),
                activation="relu",
                name="audio_head_dense",
            )(x)

        if dropout_rate > 0.0:
            x = tf.keras.layers.Dropout(
                dropout_rate,
                seed=random_seed,
                name="audio_head_dropout",
            )(x)

        outputs = tf.keras.layers.Dense(
            1,
            activation="sigmoid",
            name="audio_output",
        )(x)

        model = tf.keras.Model(
            inputs=inputs,
            outputs=outputs,
            name="EfficientNetB0_Audio",
        )

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
            loss="binary_crossentropy",
            metrics=[
                tf.keras.metrics.BinaryAccuracy(name="accuracy"),
                tf.keras.metrics.Precision(name="precision"),
                tf.keras.metrics.Recall(name="recall"),
                tf.keras.metrics.AUC(name="auc"),
            ],
        )

        logger.info(
            "EfficientNetB0_Audio compiled (trainable_weights=%d, total_params=%d).",
            len(model.trainable_weights),
            model.count_params(),
        )
        return model
