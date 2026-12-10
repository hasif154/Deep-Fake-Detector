"""CLI to prepare timestamp-aligned visual crops and audio Mel-spectrogram segments."""
import argparse
import csv
import json
import logging
import os
import sys
import wave
from typing import Any, Dict, List, Optional, Tuple

import yaml

# Append project root directory to path to support standalone execution
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common.config import load_config
from common.exceptions import DatasetError, PreprocessingError
from common.file_utils import ensure_dir
from common.logger import setup_logging
from preprocessing.manifest import (
    assign_leakage_free_splits,
    build_asvspoof_manifest,
    build_fakeavceleb_manifest,
    read_manifest,
    validate_no_split_leakage,
    write_manifests,
)

logger = logging.getLogger("scripts.prepare_multimodal_dataset")

ALIGNMENT_COLUMNS: List[str] = [
    "sample_id",
    "segment_idx",
    "dataset_source",
    "subject_id",
    "source_clip_id",
    "split",
    "start_sec",
    "end_sec",
    "frame_start",
    "frame_end",
    "has_video",
    "has_audio",
    "visual_label",
    "audio_label",
    "multimodal_label",
    "spectrogram_path",
    "visual_crop_paths",
    "num_visual_crops",
]


def _load_merged_config(config_dir: str) -> Dict[str, Any]:
    abs_config_dir = os.path.abspath(config_dir)
    config = load_config(abs_config_dir)
    audio_cfg_path = os.path.join(abs_config_dir, "audio.yaml")
    if os.path.isfile(audio_cfg_path):
        with open(audio_cfg_path, "r", encoding="utf-8") as f:
            audio_data = yaml.safe_load(f)
            if isinstance(audio_data, dict):
                config.update(audio_data)
    return config


def _is_manifest_csv(path: str) -> bool:
    if not path.lower().endswith(".csv") or not os.path.isfile(path):
        return False
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, [])
    header_set = {col.strip() for col in header}
    return {"sample_id", "has_video", "has_audio"}.issubset(header_set)


def _load_source_records(
    manifest_path: str,
    source: str,
    raw_root: Optional[str],
    config: Dict[str, Any],
) -> List[Dict[str, Any]]:
    if _is_manifest_csv(manifest_path):
        return read_manifest(manifest_path)

    multimodal_cfg = config.get("multimodal", {})
    raw_sources = multimodal_cfg.get("raw_sources", {})

    if source == "asvspoof":
        default_root = raw_sources.get("asvspoof", {}).get("path") or os.path.dirname(os.path.abspath(manifest_path))
        return build_asvspoof_manifest(manifest_path, raw_root or default_root)

    if source == "fakeavceleb":
        default_root = raw_sources.get("fakeavceleb", {}).get("path") or os.path.dirname(os.path.abspath(manifest_path))
        return build_fakeavceleb_manifest(manifest_path, raw_root or default_root)

    raise DatasetError(
        f"Unsupported input for --source '{source}': expected a manifest CSV with "
        f"sample_id/has_video/has_audio columns at {manifest_path}"
    )


def _wav_duration_seconds(wav_path: str) -> float:
    with wave.open(wav_path, "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return (frames / float(rate)) if rate > 0 else 0.0


def _extract_visual_crops(
    video_path: str,
    crops_dir: str,
    detector: Any,
    config: Dict[str, Any],
    fps: float,
) -> List[Dict[str, Any]]:
    """Extracts aligned face crops from a video and returns per-frame crop metadata."""
    from common.image_utils import save_image
    from preprocessing.face_cropper import crop_face
    from preprocessing.frame_extractor import extract_frames
    from preprocessing.image_resizer import resize_image
    from preprocessing.validator import validate_image

    prep_cfg = config.get("preprocessing", {})
    frame_skip = int(prep_cfg.get("frame_skip", 10))
    crop_padding = float(prep_cfg.get("crop_padding", 0.15))
    min_face_size = int(prep_cfg.get("min_face_size", 30))
    target_size = prep_cfg.get("target_size", {"width": 224, "height": 224})
    target_w = int(target_size.get("width", 224))
    target_h = int(target_size.get("height", 224))

    frames = extract_frames(video_path, frame_skip=frame_skip)
    if not frames:
        return []

    ensure_dir(crops_dir)
    saved_crops: List[Dict[str, Any]] = []
    safe_fps = fps if fps > 0 else 25.0

    for frame_idx, frame in frames:
        bbox = detector.detect_largest_face(frame, min_face_size=min_face_size)
        if bbox is None:
            continue
        cropped = crop_face(frame, bbox, padding=crop_padding)
        if not validate_image(cropped, min_width=min_face_size, min_height=min_face_size):
            continue
        resized = resize_image(cropped, target_width=target_w, target_height=target_h)
        out_path = os.path.join(crops_dir, f"frame_{frame_idx:06d}.jpg")
        if save_image(resized, out_path):
            saved_crops.append(
                {
                    "frame_idx": int(frame_idx),
                    "timestamp_sec": float(frame_idx) / safe_fps,
                    "path": out_path,
                }
            )
    return saved_crops


def _probe_has_audio(media_path: str) -> bool:
    from common.audio_utils import probe_audio_stream

    probe_result = probe_audio_stream(media_path)
    if isinstance(probe_result, dict):
        return bool(probe_result.get("has_audio", False))
    return bool(probe_result)


def _prepare_audio_segments(
    source_media_path: str,
    wav_path: str,
    spec_dir: str,
    fps: float,
    total_frames: int,
    segment_seconds: float,
    hop_seconds: float,
    sample_rate: int,
    spec_preprocessor: Any,
) -> Tuple[bool, List[Dict[str, Any]]]:
    """Extracts 16kHz mono WAV, segments audio, and saves EfficientNet Mel-spectrograms."""
    from common.audio_utils import extract_audio_wav
    from preprocessing.audio_extractor import segment_audio_aligned
    from preprocessing.spectrogram import save_spectrogram

    if not _probe_has_audio(source_media_path):
        return False, []

    ensure_dir(os.path.dirname(wav_path))
    try:
        extract_result = extract_audio_wav(source_media_path, wav_path, sample_rate=sample_rate)
    except Exception as exc:
        logger.warning(f"Audio extraction unavailable/failed for {source_media_path}: {exc}")
        return False, []

    if extract_result is False or extract_result is None:
        if not os.path.isfile(wav_path) or os.path.getsize(wav_path) <= 44:
            return False, []

    if not os.path.isfile(wav_path) or os.path.getsize(wav_path) <= 44:
        return False, []

    effective_fps = fps if fps > 0 else 25.0
    effective_frames = total_frames
    if effective_frames <= 0:
        duration_sec = _wav_duration_seconds(wav_path)
        effective_frames = max(1, int(round(duration_sec * effective_fps)))

    segments = segment_audio_aligned(
        wav_path,
        fps=effective_fps,
        total_frames=effective_frames,
        segment_seconds=segment_seconds,
        hop_seconds=hop_seconds,
        sample_rate=sample_rate,
    )

    ensure_dir(spec_dir)
    prepared_segments: List[Dict[str, Any]] = []
    for seg_idx, seg in enumerate(segments):
        samples = seg.get("samples")
        if samples is None:
            samples = seg.get("audio")
        if samples is None:
            samples = seg.get("waveform")
        if samples is None:
            continue

        tensor = spec_preprocessor.to_efficientnet_input(samples, sample_rate=sample_rate)
        spec_path = os.path.join(spec_dir, f"seg_{seg_idx:04d}.npy")
        save_spectrogram(tensor, spec_path)

        prepared_segments.append(
            {
                "segment_idx": seg_idx,
                "start_sec": float(seg.get("start_sec", seg_idx * hop_seconds)),
                "end_sec": float(seg.get("end_sec", seg_idx * hop_seconds + segment_seconds)),
                "frame_start": seg.get("frame_start"),
                "frame_end": seg.get("frame_end"),
                "spectrogram_path": spec_path,
            }
        )

    return True, prepared_segments


def _match_crops_to_segment(
    crops: List[Dict[str, Any]],
    start_sec: float,
    end_sec: float,
    frame_start: Optional[int],
    frame_end: Optional[int],
) -> List[str]:
    matched: List[str] = []
    for crop in crops:
        if frame_start is not None and frame_end is not None:
            if frame_start <= crop["frame_idx"] <= frame_end:
                matched.append(crop["path"])
        elif start_sec <= crop["timestamp_sec"] <= end_sec:
            matched.append(crop["path"])
    return matched


def _write_alignment_metadata(
    alignment_rows: List[Dict[str, Any]], output_dir: str
) -> Tuple[str, str]:
    ensure_dir(output_dir)
    json_path = os.path.join(output_dir, "alignment_metadata.json")
    csv_path = os.path.join(output_dir, "alignment_metadata.csv")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(alignment_rows, f, indent=2)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ALIGNMENT_COLUMNS)
        writer.writeheader()
        for row in alignment_rows:
            csv_row = dict(row)
            csv_row["visual_crop_paths"] = json.dumps(row.get("visual_crop_paths", []))
            for key in ("visual_label", "audio_label", "multimodal_label", "frame_start", "frame_end"):
                if csv_row.get(key) is None:
                    csv_row[key] = ""
            writer.writerow(csv_row)

    return json_path, csv_path


def run_prepare_multimodal(
    config_dir: str,
    manifest_path: str,
    output_dir: str,
    source: str = "generic",
    raw_root: Optional[str] = None,
    segment_seconds: float = 3.0,
    hop_seconds: float = 1.5,
    sample_rate: int = 16000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Prepares aligned visual face crops, audio spectrograms, and alignment metadata."""
    from common.video_utils import get_video_info
    from preprocessing.face_detector import FaceDetector
    from preprocessing.spectrogram import AudioSpectrogramPreprocessor

    abs_config_dir = os.path.abspath(config_dir)
    setup_logging(os.path.join(abs_config_dir, "logging.yaml"))
    config = _load_merged_config(abs_config_dir)

    records = _load_source_records(manifest_path, source=source, raw_root=raw_root, config=config)
    multimodal_cfg = config.get("multimodal", {})
    if any(not rec.get("split") for rec in records):
        split_ratios = multimodal_cfg.get("split_ratios")
        records = assign_leakage_free_splits(records, split_ratios=split_ratios, seed=seed)
    else:
        validate_no_split_leakage(records)

    ensure_dir(output_dir)
    visual_root = os.path.join(output_dir, "visual_crops")
    audio_wav_root = os.path.join(output_dir, "audio_wav")
    spec_root = os.path.join(output_dir, "spectrograms")
    manifests_out_dir = os.path.join(output_dir, "manifests")

    audio_cfg = config.get("audio", {})
    effective_sr = int(audio_cfg.get("sample_rate", sample_rate))
    effective_seg_sec = float(audio_cfg.get("segment_seconds", segment_seconds))
    effective_hop_sec = float(audio_cfg.get("hop_seconds", hop_seconds))

    spec_preprocessor = AudioSpectrogramPreprocessor(config)
    min_det_conf = float(config.get("preprocessing", {}).get("min_detection_confidence", 0.5))

    has_any_video = any(rec.get("has_video") for rec in records)
    detector = FaceDetector(min_detection_confidence=min_det_conf) if has_any_video else None

    alignment_rows: List[Dict[str, Any]] = []
    stats = {
        "total_samples": len(records),
        "processed_visual": 0,
        "processed_audio": 0,
        "silent_videos": 0,
        "segments_created": 0,
        "failed_samples": 0,
    }

    try:
        for rec in records:
            sample_id = rec["sample_id"]
            split = rec.get("split") or "train"
            crops: List[Dict[str, Any]] = []
            fps = 0.0
            total_frames = 0

            if rec["has_video"]:
                video_path = rec.get("video_path", "")
                if not video_path or not os.path.isfile(video_path):
                    logger.warning(f"Video file missing for {sample_id}: {video_path}")
                    stats["failed_samples"] += 1
                    continue

                vinfo = get_video_info(video_path)
                if not vinfo.get("valid"):
                    logger.warning(f"Invalid video file for {sample_id}: {video_path}")
                    stats["failed_samples"] += 1
                    continue

                fps = float(vinfo.get("fps", 0.0))
                total_frames = int(vinfo.get("frame_count", 0))
                crops_dir = os.path.join(visual_root, split, sample_id)
                crops = _extract_visual_crops(video_path, crops_dir, detector, config, fps)
                stats["processed_visual"] += 1

            audio_segments: List[Dict[str, Any]] = []
            if rec["has_audio"]:
                media_for_audio = rec.get("audio_path") or rec.get("video_path", "")
                if media_for_audio and os.path.isfile(media_for_audio):
                    wav_path = os.path.join(audio_wav_root, split, f"{sample_id}.wav")
                    spec_dir = os.path.join(spec_root, split, sample_id)
                    audio_ok, audio_segments = _prepare_audio_segments(
                        source_media_path=media_for_audio,
                        wav_path=wav_path,
                        spec_dir=spec_dir,
                        fps=fps,
                        total_frames=total_frames,
                        segment_seconds=effective_seg_sec,
                        hop_seconds=effective_hop_sec,
                        sample_rate=effective_sr,
                        spec_preprocessor=spec_preprocessor,
                    )
                    if not audio_ok:
                        logger.warning(f"No usable audio stream for {sample_id}; marking has_audio=False")
                        rec["has_audio"] = False
                        rec["audio_path"] = ""
                        if rec["has_video"]:
                            stats["silent_videos"] += 1
                    else:
                        rec["audio_path"] = wav_path
                        stats["processed_audio"] += 1
                else:
                    logger.warning(f"Audio source missing for {sample_id}; marking has_audio=False")
                    rec["has_audio"] = False
                    rec["audio_path"] = ""

            if audio_segments:
                for seg in audio_segments:
                    matched_crops = (
                        _match_crops_to_segment(
                            crops,
                            seg["start_sec"],
                            seg["end_sec"],
                            seg.get("frame_start"),
                            seg.get("frame_end"),
                        )
                        if rec["has_video"]
                        else []
                    )
                    alignment_rows.append(
                        {
                            "sample_id": sample_id,
                            "segment_idx": seg["segment_idx"],
                            "dataset_source": rec["dataset_source"],
                            "subject_id": rec["subject_id"],
                            "source_clip_id": rec["source_clip_id"],
                            "split": split,
                            "start_sec": round(seg["start_sec"], 4),
                            "end_sec": round(seg["end_sec"], 4),
                            "frame_start": seg.get("frame_start") if rec["has_video"] else None,
                            "frame_end": seg.get("frame_end") if rec["has_video"] else None,
                            "has_video": rec["has_video"],
                            "has_audio": rec["has_audio"],
                            "visual_label": rec["visual_label"],
                            "audio_label": rec["audio_label"],
                            "multimodal_label": rec["multimodal_label"],
                            "spectrogram_path": seg["spectrogram_path"],
                            "visual_crop_paths": matched_crops,
                            "num_visual_crops": len(matched_crops),
                        }
                    )
                    stats["segments_created"] += 1
            elif rec["has_video"] and crops:
                duration_sec = (total_frames / fps) if fps > 0 else 0.0
                alignment_rows.append(
                    {
                        "sample_id": sample_id,
                        "segment_idx": 0,
                        "dataset_source": rec["dataset_source"],
                        "subject_id": rec["subject_id"],
                        "source_clip_id": rec["source_clip_id"],
                        "split": split,
                        "start_sec": 0.0,
                        "end_sec": round(duration_sec, 4),
                        "frame_start": 0,
                        "frame_end": max(0, total_frames - 1),
                        "has_video": rec["has_video"],
                        "has_audio": False,
                        "visual_label": rec["visual_label"],
                        "audio_label": rec["audio_label"],
                        "multimodal_label": rec["multimodal_label"],
                        "spectrogram_path": "",
                        "visual_crop_paths": [c["path"] for c in crops],
                        "num_visual_crops": len(crops),
                    }
                )
                stats["segments_created"] += 1
    finally:
        if detector is not None:
            detector.close()

    validate_no_split_leakage(records)
    manifest_paths = write_manifests(records, manifests_out_dir)
    json_path, csv_path = _write_alignment_metadata(alignment_rows, output_dir)

    stats["manifest_paths"] = manifest_paths
    stats["alignment_json"] = json_path
    stats["alignment_csv"] = csv_path
    logger.info(f"Multimodal dataset preparation complete: {stats}")
    return stats


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Prepare timestamp-aligned visual crops and audio Mel-spectrogram segments."
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        help="Path to configuration directory containing split YAML files.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="Path to input manifest CSV, FakeAVCeleb meta_data.csv, or ASVspoof protocol file.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Output directory for aligned visual crops, spectrograms, metadata, and manifests.",
    )
    parser.add_argument(
        "--source",
        type=str,
        choices=["fakeavceleb", "asvspoof", "generic"],
        default="generic",
        help="Dataset source type (fakeavceleb, asvspoof, or generic manifest).",
    )
    parser.add_argument(
        "--raw-root",
        type=str,
        default=None,
        help="Optional root directory of raw media files when --manifest is raw dataset metadata.",
    )
    parser.add_argument(
        "--segment-seconds",
        type=float,
        default=3.0,
        help="Duration of each audio/multimodal alignment window in seconds.",
    )
    parser.add_argument(
        "--hop-seconds",
        type=float,
        default=1.5,
        help="Hop stride between consecutive segments in seconds.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for leakage-free split assignment when splits are not yet assigned.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        run_prepare_multimodal(
            config_dir=args.config_dir,
            manifest_path=args.manifest,
            output_dir=args.output_dir,
            source=args.source,
            raw_root=args.raw_root,
            segment_seconds=args.segment_seconds,
            hop_seconds=args.hop_seconds,
            seed=args.seed,
        )
    except (DatasetError, PreprocessingError, Exception) as exc:
        logger.critical(f"Multimodal dataset preparation failed: {exc}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
