"""Dedicated audio Mel-spectrogram preprocessing for EfficientNetB0."""
import logging
import os
from typing import Any, Dict, Optional

import cv2
import librosa
import numpy as np

from common.exceptions import PreprocessingError
from common.file_utils import ensure_dir

logger = logging.getLogger(__name__)


def save_spectrogram(tensor: np.ndarray, output_path: str) -> str:
    """Persists a preprocessed spectrogram tensor to disk.

    Saves float32 tensors Losslessly as ``.npy`` by default (preserving
    per-channel z-score values), or renders an 8-bit preview when given an
    image extension (``.png``, ``.jpg``, ``.jpeg``).

    Args:
        tensor: Spectrogram array (e.g., shape ``(224, 224, 3)``).
        output_path: Destination file path.

    Returns:
        str: The actual path written to disk.

    Raises:
        PreprocessingError: If ``tensor`` is empty or writing fails.
    """
    arr = np.asarray(tensor, dtype=np.float32)
    if arr.size == 0:
        raise PreprocessingError("Cannot save an empty spectrogram tensor.")

    if not output_path:
        raise PreprocessingError("output_path must be a non-empty path.")

    parent_dir = os.path.dirname(os.path.abspath(output_path))
    if parent_dir:
        ensure_dir(parent_dir)

    lower = output_path.lower()
    if lower.endswith((".png", ".jpg", ".jpeg")):
        min_val = float(np.min(arr))
        max_val = float(np.max(arr))
        if max_val - min_val > 1e-8:
            scaled = ((arr - min_val) / (max_val - min_val) * 255.0).astype(np.uint8)
        else:
            scaled = np.zeros(arr.shape, dtype=np.uint8)
        if not cv2.imwrite(output_path, scaled):
            raise PreprocessingError(f"Failed to write spectrogram image to {output_path}")
        return output_path

    final_path = output_path if lower.endswith(".npy") else f"{output_path}.npy"
    try:
        np.save(final_path, arr)
    except Exception as exc:
        raise PreprocessingError(f"Failed to save spectrogram array to {final_path}: {exc}") from exc
    return final_path


class AudioSpectrogramPreprocessor:
    """Dedicated log-Mel + delta + delta-delta spectrogram preprocessor.

    Produces ``(target_height, target_width, 3)`` float32 tensors normalized via
    per-channel z-score standardization rather than RGB ``[0, 1]`` scaling.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None) -> None:
        raw_cfg = config or {}
        audio_cfg = raw_cfg.get("audio", raw_cfg) if isinstance(raw_cfg, dict) else {}

        self.sample_rate: int = int(audio_cfg.get("sample_rate", 16000))
        self.n_mels: int = int(audio_cfg.get("n_mels", 128))
        self.n_fft: int = int(audio_cfg.get("n_fft", 1024))
        self.hop_length: int = int(audio_cfg.get("hop_length", 256))
        self.fmin: float = float(audio_cfg.get("fmin", 20))
        self.fmax: float = float(audio_cfg.get("fmax", 8000))
        self.top_db: float = float(audio_cfg.get("top_db", 80.0))
        self.target_height: int = int(audio_cfg.get("target_height", 224))
        self.target_width: int = int(audio_cfg.get("target_width", 224))
        self.channels: int = int(audio_cfg.get("channels", 3))
        self.normalization: str = str(audio_cfg.get("normalization", "per_channel_zscore"))

    def compute_log_mel(
        self, samples: np.ndarray, sample_rate: Optional[int] = None
    ) -> np.ndarray:
        """Computes a log-scaled Mel spectrogram of shape ``(n_mels, time_frames)``."""
        sr = int(sample_rate or self.sample_rate)
        if sr <= 0:
            raise PreprocessingError(f"sample_rate must be positive, got {sr}")

        waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            raise PreprocessingError("Cannot compute log-Mel spectrogram from empty audio.")

        effective_fmax = min(self.fmax, sr / 2.0)
        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=sr,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            n_mels=self.n_mels,
            fmin=self.fmin,
            fmax=effective_fmax,
            power=2.0,
        )

        ref_fn = np.max if float(np.max(mel_spec)) > 0.0 else 1.0
        log_mel = librosa.power_to_db(mel_spec, ref=ref_fn, top_db=self.top_db)
        return np.asarray(log_mel, dtype=np.float32)

    @staticmethod
    def _compute_deltas(log_mel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Computes first- and second-order temporal deltas safely for any width."""
        time_frames = log_mel.shape[1]
        if time_frames < 3:
            zeros = np.zeros_like(log_mel, dtype=np.float32)
            return zeros, zeros.copy()

        width = min(9, time_frames if time_frames % 2 == 1 else time_frames - 1)
        width = max(3, width)
        delta = librosa.feature.delta(log_mel, width=width, order=1)
        delta2 = librosa.feature.delta(log_mel, width=width, order=2)
        return np.asarray(delta, dtype=np.float32), np.asarray(delta2, dtype=np.float32)

    @staticmethod
    def _per_channel_zscore(tensor: np.ndarray) -> np.ndarray:
        """Standardizes each channel independently to zero mean and unit variance."""
        out = np.empty_like(tensor, dtype=np.float32)
        for ch_idx in range(tensor.shape[-1]):
            channel = tensor[:, :, ch_idx]
            mean = float(np.mean(channel))
            std = float(np.std(channel))
            if std > 1e-6:
                out[:, :, ch_idx] = (channel - mean) / std
            else:
                out[:, :, ch_idx] = channel - mean
        return out

    def to_efficientnet_input(
        self, samples: np.ndarray, sample_rate: Optional[int] = None
    ) -> np.ndarray:
        """Converts 1D audio samples into a 3-channel EfficientNetB0 input tensor.

        Channels are ``[log_mel, delta, delta2]``, resized to
        ``(target_height, target_width, 3)`` float32 and standardized with
        per-channel z-score normalization (never RGB ``/255.0`` scaling).
        """
        log_mel = self.compute_log_mel(samples, sample_rate=sample_rate)
        delta, delta2 = self._compute_deltas(log_mel)

        if self.channels == 1:
            stacked = log_mel[:, :, np.newaxis]
        else:
            stacked = np.stack([log_mel, delta, delta2], axis=-1).astype(np.float32)

        resized = cv2.resize(
            stacked,
            (self.target_width, self.target_height),
            interpolation=cv2.INTER_LINEAR,
        )
        if resized.ndim == 2:
            resized = resized[:, :, np.newaxis]
        resized = np.asarray(resized, dtype=np.float32)

        if self.normalization == "per_channel_zscore":
            resized = self._per_channel_zscore(resized)

        return np.asarray(resized, dtype=np.float32)

    @staticmethod
    def save_spectrogram(tensor: np.ndarray, output_path: str) -> str:
        """Delegates to module-level ``save_spectrogram``."""
        return save_spectrogram(tensor, output_path)
