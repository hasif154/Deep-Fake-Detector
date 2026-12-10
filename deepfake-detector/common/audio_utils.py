"""Audio probing and FFmpeg-based WAV extraction helpers."""
import logging
import os
import re
import shutil
import subprocess
from typing import Any, Dict, Optional

from common.exceptions import PreprocessingError
from common.file_utils import ensure_dir

logger = logging.getLogger(__name__)

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_AUDIO_STREAM_RE = re.compile(
    r"Stream\s+#\d+:\d+(?:\[[^\]]+\])?(?:\([^)]*\))?:\s*Audio:\s*([^\r\n]+)"
)
_SAMPLE_RATE_RE = re.compile(r"(\d+)\s*Hz", re.IGNORECASE)
_CHANNELS_NUM_RE = re.compile(r"(\d+)\s*channels?", re.IGNORECASE)


def get_ffmpeg_executable() -> str:
    """Resolves the FFmpeg binary from system PATH or imageio-ffmpeg.

    Returns:
        str: Absolute or resolvable path to the FFmpeg executable.

    Raises:
        PreprocessingError: If FFmpeg cannot be located.
    """
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path and os.path.exists(ffmpeg_path):
        return ffmpeg_path

    try:
        import imageio_ffmpeg

        exe_path = imageio_ffmpeg.get_ffmpeg_exe()
        if exe_path and os.path.exists(exe_path):
            return exe_path
    except Exception as exc:
        logger.debug("imageio_ffmpeg lookup failed: %s", exc)

    raise PreprocessingError(
        "FFmpeg executable not found on PATH or via imageio-ffmpeg."
    )


def _parse_channels(audio_desc: str) -> Optional[int]:
    """Extracts channel count from an FFmpeg audio stream description."""
    lower = audio_desc.lower()
    if "mono" in lower:
        return 1
    if "stereo" in lower:
        return 2
    if "5.1" in lower:
        return 6
    if "7.1" in lower:
        return 8
    match = _CHANNELS_NUM_RE.search(audio_desc)
    if match:
        return int(match.group(1))
    return None


def _parse_duration(stderr_text: str) -> float:
    """Extracts media duration in seconds from FFmpeg stderr output."""
    match = _DURATION_RE.search(stderr_text)
    if not match:
        return 0.0
    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = float(match.group(3))
    return hours * 3600.0 + minutes * 60.0 + seconds


def probe_audio_stream(video_path: str) -> Dict[str, Any]:
    """Probes a media file for an audio stream using FFmpeg.

    Never crashes on silent videos; raises PreprocessingError on missing or
    corrupt/unreadable media files.

    Args:
        video_path: Path to the video or audio file.

    Returns:
        Dict[str, Any]: Metadata dictionary with keys:
            'has_audio' (bool), 'sample_rate' (Optional[int]),
            'channels' (Optional[int]), 'duration_seconds' (float),
            'codec' (Optional[str]).

    Raises:
        PreprocessingError: If the file does not exist or cannot be parsed by FFmpeg.
    """
    if not video_path or not os.path.isfile(video_path):
        raise PreprocessingError(f"Media file not found: {video_path}")

    ffmpeg_exe = get_ffmpeg_executable()
    cmd = [ffmpeg_exe, "-hide_banner", "-i", video_path]

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except Exception as exc:
        raise PreprocessingError(f"Failed to execute FFmpeg probe on {video_path}: {exc}") from exc

    stderr_text = proc.stderr or ""
    if "Input #0" not in stderr_text:
        raise PreprocessingError(
            f"Invalid or corrupt media file '{video_path}': {stderr_text.strip()}"
        )

    duration_seconds = _parse_duration(stderr_text)
    audio_match = _AUDIO_STREAM_RE.search(stderr_text)
    if not audio_match:
        return {
            "has_audio": False,
            "sample_rate": None,
            "channels": None,
            "duration_seconds": duration_seconds,
            "codec": None,
        }

    audio_desc = audio_match.group(1).strip()
    first_part = audio_desc.split(",")[0].strip()
    codec = first_part.split()[0] if first_part else None

    sr_match = _SAMPLE_RATE_RE.search(audio_desc)
    sample_rate = int(sr_match.group(1)) if sr_match else None
    channels = _parse_channels(audio_desc)

    return {
        "has_audio": True,
        "sample_rate": sample_rate,
        "channels": channels,
        "duration_seconds": duration_seconds,
        "codec": codec,
    }


def extract_audio_wav(
    video_path: str,
    output_wav_path: str,
    sample_rate: int = 16000,
    mono: bool = True,
) -> Dict[str, Any]:
    """Extracts the audio track of a video into a PCM WAV file using FFmpeg.

    Handles silent videos cleanly by returning ``has_audio=False`` without
    raising an error. Raises ``PreprocessingError`` on missing or corrupt videos.

    Args:
        video_path: Path to the source video file.
        output_wav_path: Destination path for the extracted WAV file.
        sample_rate: Target audio sample rate in Hz.
        mono: Whether to downmix audio to single-channel mono.

    Returns:
        Dict[str, Any]: Extraction metadata containing 'has_audio',
            'output_wav_path', 'sample_rate', 'channels',
            'duration_seconds', and 'codec'.

    Raises:
        PreprocessingError: If the video is missing/corrupt or FFmpeg fails.
    """
    if sample_rate <= 0:
        raise PreprocessingError(f"sample_rate must be positive, got {sample_rate}")

    probe = probe_audio_stream(video_path)
    target_channels = 1 if mono else (probe.get("channels") or 2)

    if not probe["has_audio"]:
        logger.info("No audio stream found in video: %s", video_path)
        return {
            "has_audio": False,
            "output_wav_path": None,
            "sample_rate": sample_rate,
            "channels": target_channels,
            "duration_seconds": probe["duration_seconds"],
            "codec": None,
        }

    parent_dir = os.path.dirname(os.path.abspath(output_wav_path))
    if parent_dir:
        ensure_dir(parent_dir)

    ffmpeg_exe = get_ffmpeg_executable()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        video_path,
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        str(sample_rate),
        "-ac",
        str(target_channels),
        output_wav_path,
    ]

    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
    except Exception as exc:
        raise PreprocessingError(f"FFmpeg WAV extraction failed for {video_path}: {exc}") from exc

    if proc.returncode != 0 or not os.path.isfile(output_wav_path) or os.path.getsize(output_wav_path) == 0:
        raise PreprocessingError(
            f"FFmpeg failed to extract audio from '{video_path}': {(proc.stderr or '').strip()}"
        )

    return {
        "has_audio": True,
        "output_wav_path": output_wav_path,
        "sample_rate": sample_rate,
        "channels": target_channels,
        "duration_seconds": probe["duration_seconds"],
        "codec": "pcm_s16le",
    }
