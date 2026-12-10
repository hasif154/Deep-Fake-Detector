"""Manifest-driven tf.data dataset loaders with split identity integrity verification."""
import csv
import json
import logging
import os
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import tensorflow as tf

from common.exceptions import DatasetError
from preprocessing.manifest import (
    _clean_str,
    _parse_bool,
    _parse_optional_label,
    read_manifest,
)
from training.dataset_loader import AugmentationPipeline, shuffle_together

logger = logging.getLogger(__name__)

_IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")
_AUDIO_EXTENSIONS = (".wav", ".flac", ".mp3", ".m4a", ".ogg")
_CANONICAL_SPLITS = ("train", "val", "test")


def _normalize_split_name(raw_split: Any) -> str:
    split = _clean_str(raw_split).lower()
    if split in {"validation", "valid"}:
        return "val"
    return split


def _resolve_record_list(
    records: Any,
) -> List[Mapping[str, Any]]:
    if hasattr(records, "to_dict") and callable(records.to_dict):
        return list(records.to_dict(orient="records"))
    return list(records)


def _extract_record_label(
    rec: Mapping[str, Any], label_column: Optional[str] = None
) -> Optional[int]:
    if label_column:
        return _parse_optional_label(rec.get(label_column))
    for col in ("label", "visual_label", "audio_label", "multimodal_label"):
        if col in rec:
            parsed = _parse_optional_label(rec.get(col))
            if parsed is not None:
                return parsed
    return None


def verify_split_identity_integrity(
    records: Sequence[Mapping[str, Any]],
    label_column: Optional[str] = None,
) -> Dict[str, Any]:
    """Checks train/val/test sets for overlapping subject_id or source_clip_id.

    Args:
        records: Sequence of manifest record mappings (or pandas DataFrame).
        label_column: Optional explicit label column to summarize class_distribution.

    Returns:
        Dict[str, Any]: Integrity report containing ``identity_independent_valid``,
        ``overlapping_subjects``, ``overlapping_clips``, ``total_samples``,
        ``split_counts``, ``identity_counts``, and ``class_distribution``.
    """
    rec_list = _resolve_record_list(records)
    split_counts: Dict[str, int] = {s: 0 for s in _CANONICAL_SPLITS}
    subject_splits: Dict[str, set] = defaultdict(set)
    clip_splits: Dict[str, set] = defaultdict(set)

    all_subjects: set = set()
    all_clips: set = set()
    split_subjects: Dict[str, set] = {s: set() for s in _CANONICAL_SPLITS}
    split_clips: Dict[str, set] = {s: set() for s in _CANONICAL_SPLITS}

    class_distribution: Dict[str, Dict[str, int]] = {
        "overall": {"0": 0, "1": 0},
        "train": {"0": 0, "1": 0},
        "val": {"0": 0, "1": 0},
        "test": {"0": 0, "1": 0},
    }

    for rec in rec_list:
        split = _normalize_split_name(rec.get("split"))
        if split:
            split_counts[split] = split_counts.get(split, 0) + 1

        subj = _clean_str(rec.get("subject_id"))
        clip = _clean_str(rec.get("source_clip_id"))

        if subj:
            all_subjects.add(subj)
            if split:
                subject_splits[subj].add(split)
                split_subjects.setdefault(split, set()).add(subj)

        if clip:
            all_clips.add(clip)
            if split:
                clip_splits[clip].add(split)
                split_clips.setdefault(split, set()).add(clip)

        label = _extract_record_label(rec, label_column=label_column)
        if label in (0, 1):
            lbl_key = str(label)
            class_distribution["overall"][lbl_key] += 1
            if split:
                if split not in class_distribution:
                    class_distribution[split] = {"0": 0, "1": 0}
                class_distribution[split][lbl_key] += 1

    overlapping_subjects = sorted(
        subj for subj, splits in subject_splits.items() if len(splits) > 1
    )
    overlapping_clips = sorted(
        clip for clip, splits in clip_splits.items() if len(splits) > 1
    )
    identity_independent_valid = (
        len(overlapping_subjects) == 0 and len(overlapping_clips) == 0
    )

    identity_counts: Dict[str, Any] = {
        "unique_subjects": len(all_subjects),
        "unique_source_clips": len(all_clips),
        "by_split": {
            split_name: {
                "subjects": len(split_subjects.get(split_name, set())),
                "source_clips": len(split_clips.get(split_name, set())),
            }
            for split_name in sorted(set(_CANONICAL_SPLITS) | set(split_counts.keys()))
        },
    }

    return {
        "identity_independent_valid": identity_independent_valid,
        "overlapping_subjects": overlapping_subjects,
        "overlapping_clips": overlapping_clips,
        "total_samples": len(rec_list),
        "split_counts": split_counts,
        "identity_counts": identity_counts,
        "class_distribution": class_distribution,
    }


def compute_balanced_class_weights(labels: Sequence[int]) -> Dict[int, float]:
    """Computes balanced binary class weights ``{0: w0, 1: w1}``.

    Returns unit weights ``{0: 1.0, 1: 1.0}`` when labels are empty or single-class
    to prevent division by zero.
    """
    parsed = [int(lbl) for lbl in labels]
    if not parsed:
        return {0: 1.0, 1: 1.0}

    count_0 = sum(1 for lbl in parsed if lbl == 0)
    count_1 = sum(1 for lbl in parsed if lbl == 1)
    if count_0 == 0 or count_1 == 0:
        logger.warning(
            "Single-class training labels encountered (class_0=%d, class_1=%d). "
            "Using unit class weights.",
            count_0,
            count_1,
        )
        return {0: 1.0, 1: 1.0}

    total = float(count_0 + count_1)
    return {
        0: float(total / (2.0 * count_0)),
        1: float(total / (2.0 * count_1)),
    }


def _resolve_existing_path(raw_path: str, search_roots: Sequence[str]) -> Optional[str]:
    cleaned = _clean_str(raw_path)
    if not cleaned:
        return None
    if os.path.exists(cleaned):
        return os.path.normpath(cleaned)
    for root in search_roots:
        if root:
            candidate = os.path.join(root, cleaned)
            if os.path.exists(candidate):
                return os.path.normpath(candidate)
    return None


def _parse_crop_paths_field(raw_val: Any) -> List[str]:
    if raw_val is None:
        return []
    if isinstance(raw_val, list):
        return [_clean_str(p) for p in raw_val if _clean_str(p)]
    text = _clean_str(raw_val)
    if not text:
        return []
    if text.startswith("["):
        try:
            loaded = json.loads(text)
            if isinstance(loaded, list):
                return [_clean_str(p) for p in loaded if _clean_str(p)]
        except Exception:
            pass
    if ";" in text:
        return [_clean_str(p) for p in text.split(";") if _clean_str(p)]
    return [text]


def _load_alignment_index(
    alignment_csv: Optional[str],
) -> Tuple[Dict[str, List[Dict[str, Any]]], str]:
    if not alignment_csv:
        return {}, ""
    if not os.path.isfile(alignment_csv):
        raise DatasetError(f"Alignment metadata CSV not found: {alignment_csv}")

    by_sample: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    with open(alignment_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = _clean_str(row.get("sample_id"))
            if sid:
                by_sample[sid].append(dict(row))
    return by_sample, os.path.dirname(os.path.abspath(alignment_csv))


def _scan_images_in_dir(directory: str) -> List[str]:
    if not directory or not os.path.isdir(directory):
        return []
    found: List[str] = []
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if fname.lower().endswith(_IMAGE_EXTENSIONS):
                found.append(os.path.normpath(os.path.join(root, fname)))
    return found


def _scan_npy_in_dir(directory: str) -> List[str]:
    if not directory or not os.path.isdir(directory):
        return []
    found: List[str] = []
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if fname.lower().endswith(".npy"):
                found.append(os.path.normpath(os.path.join(root, fname)))
    return found


def _collect_visual_crops_for_record(
    rec: Mapping[str, Any],
    split: str,
    alignment_rows: List[Dict[str, Any]],
    search_roots: Sequence[str],
    processed_crops_dirs: Sequence[str],
) -> List[str]:
    seen: set = set()
    crops: List[str] = []

    def add_path(candidate: Optional[str]) -> None:
        if candidate and os.path.isfile(candidate):
            norm = os.path.normpath(candidate)
            if norm not in seen:
                seen.add(norm)
                crops.append(norm)

    # 1. Explicit alignment_csv crop paths (deduplicated across overlapping segments)
    for arow in alignment_rows:
        for raw_crop in _parse_crop_paths_field(arow.get("visual_crop_paths")):
            add_path(_resolve_existing_path(raw_crop, search_roots))

    if crops:
        return crops

    # 2. Scan processed_crops_dir candidates
    sample_id = _clean_str(rec.get("sample_id"))
    label = rec.get("visual_label")
    label_folder = "real" if label == 0 else ("fake" if label == 1 else "")
    for base_dir in processed_crops_dirs:
        if not base_dir or not os.path.isdir(base_dir):
            continue
        candidate_dirs = [
            os.path.join(base_dir, split, sample_id) if split and sample_id else "",
            os.path.join(base_dir, sample_id) if sample_id else "",
            os.path.join(base_dir, label_folder, sample_id) if label_folder and sample_id else "",
            os.path.join(base_dir, split, label_folder, sample_id)
            if split and label_folder and sample_id
            else "",
        ]
        for cdir in candidate_dirs:
            for img_path in _scan_images_in_dir(cdir):
                add_path(img_path)
        if crops:
            return crops

    # 3. Fallback: scan image files under video_path (directory or single image file)
    video_path = _resolve_existing_path(_clean_str(rec.get("video_path")), search_roots)
    if video_path:
        if os.path.isdir(video_path):
            for img_path in _scan_images_in_dir(video_path):
                add_path(img_path)
        elif os.path.isfile(video_path) and video_path.lower().endswith(_IMAGE_EXTENSIONS):
            add_path(video_path)

    return crops


def _empty_typed_dataset(
    height: int,
    width: int,
    channels: int,
    batch_size: int,
) -> tf.data.Dataset:
    dummy_x = tf.zeros((height, width, channels), dtype=tf.float32)
    dummy_y = tf.constant(0, dtype=tf.int32)
    return tf.data.Dataset.from_tensors((dummy_x, dummy_y)).batch(batch_size).repeat(0)


def _build_split_class_distribution(
    train_labels: Sequence[int],
    val_labels: Sequence[int],
    test_labels: Sequence[int],
) -> Dict[str, Dict[str, int]]:
    def counts(lbls: Sequence[int]) -> Dict[str, int]:
        c0 = sum(1 for x in lbls if x == 0)
        c1 = sum(1 for x in lbls if x == 1)
        return {"0": c0, "1": c1}

    all_labels = list(train_labels) + list(val_labels) + list(test_labels)
    return {
        "overall": counts(all_labels),
        "train": counts(train_labels),
        "val": counts(val_labels),
        "test": counts(test_labels),
    }


def load_visual_manifest_datasets(
    manifest_csv: str,
    alignment_csv: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[str, Any]]:
    """Loads train/val/test visual face-crop datasets from a manifest CSV.

    Maintains ``[0.0, 1.0]`` float32 normalization consistent with
    ``MobileNetV2Builder`` and visual inference modules, and applies training
    augmentation strictly to the training split.
    """
    cfg = config or {}
    paths_cfg = cfg.get("paths", {})
    training_cfg = cfg.get("training", {})
    prep_cfg = cfg.get("dataset_preparation", {})

    img_height = int(training_cfg.get("img_height", 224))
    img_width = int(training_cfg.get("img_width", 224))
    img_channels = int(training_cfg.get("img_channels", 3))
    batch_size = int(training_cfg.get("batch_size", 32))
    random_seed = int(cfg.get("random_seed", 42))

    shuffle_buffer_size = int(prep_cfg.get("shuffle_buffer_size", 1000))
    cache_setting = prep_cfg.get("cache", False)
    prefetch_setting = prep_cfg.get("prefetch", True)
    aug_cfg = prep_cfg.get("augmentation", {})

    manifest_records = read_manifest(manifest_csv)
    visual_records = [
        rec
        for rec in manifest_records
        if _parse_bool(rec.get("has_video")) and _parse_optional_label(rec.get("visual_label")) is not None
    ]
    if not visual_records:
        raise DatasetError(
            f"No visual records (has_video=True with non-empty visual_label) found in {manifest_csv}"
        )

    integrity = verify_split_identity_integrity(visual_records, label_column="visual_label")
    if not integrity["identity_independent_valid"]:
        logger.warning(
            "Split identity overlap detected in visual manifest %s: subjects=%s, clips=%s",
            manifest_csv,
            integrity["overlapping_subjects"],
            integrity["overlapping_clips"],
        )

    alignment_index, alignment_dir = _load_alignment_index(alignment_csv)
    manifest_dir = os.path.dirname(os.path.abspath(manifest_csv))
    dataset_root = _clean_str(paths_cfg.get("dataset_root"))
    search_roots = [alignment_dir, manifest_dir, dataset_root, os.getcwd()]

    processed_crops_dirs = [
        _clean_str(paths_cfg.get("processed_crops_dir")),
        _clean_str(prep_cfg.get("processed_crops_dir")),
        os.path.join(dataset_root, "processed", "visual_crops") if dataset_root else "",
        os.path.join(dataset_root, "visual_crops") if dataset_root else "",
        os.path.join(alignment_dir, "visual_crops") if alignment_dir else "",
    ]

    split_files: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_labels: Dict[str, List[int]] = {"train": [], "val": [], "test": []}

    for rec in visual_records:
        split = _normalize_split_name(rec.get("split")) or "train"
        if split not in split_files:
            logger.warning("Unknown split '%s' for sample %s; skipping.", split, rec.get("sample_id"))
            continue

        label = int(rec["visual_label"])
        sid = _clean_str(rec.get("sample_id"))
        crops = _collect_visual_crops_for_record(
            rec=rec,
            split=split,
            alignment_rows=alignment_index.get(sid, []),
            search_roots=search_roots,
            processed_crops_dirs=processed_crops_dirs,
        )
        for crop_path in crops:
            split_files[split].append(crop_path)
            split_labels[split].append(label)

    total_crops = sum(len(v) for v in split_files.values())
    if total_crops == 0:
        raise DatasetError(
            f"No readable visual face crops found for manifest {manifest_csv} "
            f"(alignment_csv={alignment_csv})."
        )

    train_files, train_labels = shuffle_together(split_files["train"], split_labels["train"], random_seed)
    val_files, val_labels = shuffle_together(split_files["val"], split_labels["val"], random_seed)
    test_files, test_labels = shuffle_together(split_files["test"], split_labels["test"], random_seed)

    def load_and_preprocess(file_path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        raw = tf.io.read_file(file_path)
        img = tf.image.decode_image(raw, channels=img_channels, expand_animations=False)
        img.set_shape([None, None, img_channels])
        img = tf.image.convert_image_dtype(img, tf.float32)  # [0.0, 1.0]
        img = tf.image.resize(img, [img_height, img_width])
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, tf.cast(label, tf.int32)

    def build_pipeline(files: List[str], labels: List[int], is_training: bool) -> tf.data.Dataset:
        if not files:
            return _empty_typed_dataset(img_height, img_width, img_channels, batch_size)

        ds = tf.data.Dataset.from_tensor_slices((files, labels))
        ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)

        if cache_setting:
            if isinstance(cache_setting, str) and cache_setting.lower() != "memory":
                ds = ds.cache(cache_setting)
            else:
                ds = ds.cache()

        if is_training:
            buf = max(1, min(shuffle_buffer_size, len(files)))
            ds = ds.shuffle(buffer_size=buf, seed=random_seed, reshuffle_each_iteration=True)
            aug_pipeline = AugmentationPipeline(aug_cfg, random_seed)
            if aug_pipeline.enabled:
                ds = ds.map(aug_pipeline, num_parallel_calls=tf.data.AUTOTUNE)

        ds = ds.batch(batch_size)
        if prefetch_setting:
            ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = build_pipeline(train_files, train_labels, is_training=True)
    val_ds = build_pipeline(val_files, val_labels, is_training=False)
    test_ds = build_pipeline(test_files, test_labels, is_training=False)

    class_weights = compute_balanced_class_weights(train_labels)
    sample_counts = {
        "train": len(train_files),
        "val": len(val_files),
        "test": len(test_files),
    }

    metadata_summary: Dict[str, Any] = {
        "modality": "visual",
        "normalization_mode": "zero_one",
        "split_strategy": "connected_components_subject_and_clip",
        "identity_independent_valid": integrity["identity_independent_valid"],
        "overlapping_subjects": integrity["overlapping_subjects"],
        "overlapping_clips": integrity["overlapping_clips"],
        "class_weights": class_weights,
        "split_counts": sample_counts,
        "sample_counts": sample_counts,
        "manifest_split_counts": integrity["split_counts"],
        "identity_counts": integrity["identity_counts"],
        "class_distribution": _build_split_class_distribution(
            train_labels, val_labels, test_labels
        ),
        "manifest_class_distribution": integrity["class_distribution"],
        "total_samples": total_crops,
        "manifest_records": len(visual_records),
    }
    return train_ds, val_ds, test_ds, metadata_summary


def _load_audio_waveform(audio_path: str, target_sr: int) -> np.ndarray:
    """Loads mono float32 waveform at ``target_sr`` using soundfile/librosa."""
    import librosa
    import soundfile as sf

    try:
        samples, sr = sf.read(audio_path, dtype="float32", always_2d=False)
        if samples.ndim > 1:
            samples = np.mean(samples, axis=1, dtype=np.float32)
        if int(sr) != int(target_sr):
            samples = librosa.resample(
                np.asarray(samples, dtype=np.float32),
                orig_sr=int(sr),
                target_sr=int(target_sr),
            )
        return np.asarray(samples, dtype=np.float32)
    except Exception:
        samples, _ = librosa.load(audio_path, sr=int(target_sr), mono=True)
        return np.asarray(samples, dtype=np.float32)


def _collect_audio_inputs_for_record(
    rec: Mapping[str, Any],
    split: str,
    alignment_rows: List[Dict[str, Any]],
    search_roots: Sequence[str],
    processed_spec_dirs: Sequence[str],
) -> List[str]:
    seen: set = set()
    inputs: List[str] = []

    def add_path(candidate: Optional[str]) -> None:
        if candidate and os.path.isfile(candidate):
            norm = os.path.normpath(candidate)
            if norm not in seen:
                seen.add(norm)
                inputs.append(norm)

    # 1. Precomputed .npy spectrograms from alignment_csv
    for arow in alignment_rows:
        spec_path = _resolve_existing_path(_clean_str(arow.get("spectrogram_path")), search_roots)
        if spec_path:
            add_path(spec_path)
    if inputs:
        return inputs

    # 2. Optional spectrogram_path on manifest record itself
    direct_spec = _resolve_existing_path(_clean_str(rec.get("spectrogram_path")), search_roots)
    if direct_spec:
        add_path(direct_spec)
        return inputs

    # 3. Scan processed spectrogram directories
    sample_id = _clean_str(rec.get("sample_id"))
    for base_dir in processed_spec_dirs:
        if not base_dir or not os.path.isdir(base_dir):
            continue
        for cdir in (
            os.path.join(base_dir, split, sample_id) if split and sample_id else "",
            os.path.join(base_dir, sample_id) if sample_id else "",
        ):
            for npy_path in _scan_npy_in_dir(cdir):
                add_path(npy_path)
        if inputs:
            return inputs

    # 4. Fallback to raw audio file (.wav/.flac/...) for on-the-fly spectrogram extraction
    audio_path = _resolve_existing_path(_clean_str(rec.get("audio_path")), search_roots)
    if audio_path and audio_path.lower().endswith(_AUDIO_EXTENSIONS):
        add_path(audio_path)

    return inputs


def load_audio_manifest_datasets(
    manifest_csv: str,
    alignment_csv: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset, Dict[str, Any]]:
    """Loads train/val/test audio spectrogram datasets from manifest and alignment CSVs.

    Filters strictly to rows where ``has_audio`` is True and ``audio_label`` is not None.
    Loads ``(224, 224, 3)`` float32 ``.npy`` spectrograms (or falls back to raw
    ``.wav``/``.flac`` via ``AudioSpectrogramPreprocessor``) without ever applying
    RGB ``/255.0`` normalization.
    """
    from preprocessing.spectrogram import AudioSpectrogramPreprocessor

    cfg = config or {}
    paths_cfg = cfg.get("paths", {})
    training_cfg = cfg.get("training", {})
    prep_cfg = cfg.get("dataset_preparation", {})
    audio_cfg = cfg.get("audio", {})

    target_height = int(audio_cfg.get("target_height", 224))
    target_width = int(audio_cfg.get("target_width", 224))
    channels = int(audio_cfg.get("channels", 3))
    sample_rate = int(audio_cfg.get("sample_rate", 16000))
    normalization_mode = str(audio_cfg.get("normalization", "per_channel_zscore"))

    batch_size = int(training_cfg.get("batch_size", 32))
    random_seed = int(cfg.get("random_seed", 42))
    shuffle_buffer_size = int(prep_cfg.get("shuffle_buffer_size", 1000))
    cache_setting = prep_cfg.get("cache", False)
    prefetch_setting = prep_cfg.get("prefetch", True)

    manifest_records = read_manifest(manifest_csv)
    audio_records = [
        rec
        for rec in manifest_records
        if _parse_bool(rec.get("has_audio")) and _parse_optional_label(rec.get("audio_label")) is not None
    ]
    if not audio_records:
        raise DatasetError(
            f"No audio records (has_audio=True with non-empty audio_label) found in {manifest_csv}"
        )

    integrity = verify_split_identity_integrity(audio_records, label_column="audio_label")
    if not integrity["identity_independent_valid"]:
        logger.warning(
            "Split identity overlap detected in audio manifest %s: subjects=%s, clips=%s",
            manifest_csv,
            integrity["overlapping_subjects"],
            integrity["overlapping_clips"],
        )

    alignment_index, alignment_dir = _load_alignment_index(alignment_csv)
    manifest_dir = os.path.dirname(os.path.abspath(manifest_csv))
    dataset_root = _clean_str(paths_cfg.get("dataset_root"))
    search_roots = [alignment_dir, manifest_dir, dataset_root, os.getcwd()]

    processed_spec_dirs = [
        _clean_str(paths_cfg.get("processed_spectrograms_dir")),
        os.path.join(dataset_root, "processed", "spectrograms") if dataset_root else "",
        os.path.join(dataset_root, "spectrograms") if dataset_root else "",
        os.path.join(alignment_dir, "spectrograms") if alignment_dir else "",
    ]

    split_files: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_labels: Dict[str, List[int]] = {"train": [], "val": [], "test": []}

    for rec in audio_records:
        split = _normalize_split_name(rec.get("split")) or "train"
        if split not in split_files:
            logger.warning("Unknown split '%s' for sample %s; skipping.", split, rec.get("sample_id"))
            continue

        label = int(rec["audio_label"])
        sid = _clean_str(rec.get("sample_id"))
        items = _collect_audio_inputs_for_record(
            rec=rec,
            split=split,
            alignment_rows=alignment_index.get(sid, []),
            search_roots=search_roots,
            processed_spec_dirs=processed_spec_dirs,
        )
        for item_path in items:
            split_files[split].append(item_path)
            split_labels[split].append(label)

    total_items = sum(len(v) for v in split_files.values())
    if total_items == 0:
        raise DatasetError(
            f"No readable audio spectrograms or audio files found for manifest {manifest_csv} "
            f"(alignment_csv={alignment_csv})."
        )

    train_files, train_labels = shuffle_together(split_files["train"], split_labels["train"], random_seed)
    val_files, val_labels = shuffle_together(split_files["val"], split_labels["val"], random_seed)
    test_files, test_labels = shuffle_together(split_files["test"], split_labels["test"], random_seed)

    spec_preprocessor = AudioSpectrogramPreprocessor(cfg)

    def _load_spec_numpy(path_bytes: bytes) -> np.ndarray:
        path = path_bytes.decode("utf-8") if isinstance(path_bytes, (bytes, bytearray)) else str(path_bytes)
        if path.lower().endswith(".npy"):
            arr = np.load(path)
            arr = np.asarray(arr, dtype=np.float32)
            if arr.ndim == 2:
                arr = np.repeat(arr[:, :, np.newaxis], channels, axis=-1)
            if arr.shape[0] != target_height or arr.shape[1] != target_width:
                arr = cv2.resize(arr, (target_width, target_height), interpolation=cv2.INTER_LINEAR)
                if arr.ndim == 2:
                    arr = arr[:, :, np.newaxis]
            return np.asarray(arr, dtype=np.float32)

        samples = _load_audio_waveform(path, target_sr=sample_rate)
        tensor = spec_preprocessor.to_efficientnet_input(samples, sample_rate=sample_rate)
        return np.asarray(tensor, dtype=np.float32)

    def load_and_preprocess(file_path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        spec = tf.numpy_function(_load_spec_numpy, [file_path], tf.float32)
        spec.set_shape([target_height, target_width, channels])
        return spec, tf.cast(label, tf.int32)

    def build_pipeline(files: List[str], labels: List[int], is_training: bool) -> tf.data.Dataset:
        if not files:
            return _empty_typed_dataset(target_height, target_width, channels, batch_size)

        ds = tf.data.Dataset.from_tensor_slices((files, labels))
        ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)

        if cache_setting:
            if isinstance(cache_setting, str) and cache_setting.lower() != "memory":
                ds = ds.cache(cache_setting)
            else:
                ds = ds.cache()

        if is_training:
            buf = max(1, min(shuffle_buffer_size, len(files)))
            ds = ds.shuffle(buffer_size=buf, seed=random_seed, reshuffle_each_iteration=True)

        ds = ds.batch(batch_size)
        if prefetch_setting:
            ds = ds.prefetch(tf.data.AUTOTUNE)
        return ds

    train_ds = build_pipeline(train_files, train_labels, is_training=True)
    val_ds = build_pipeline(val_files, val_labels, is_training=False)
    test_ds = build_pipeline(test_files, test_labels, is_training=False)

    class_weights = compute_balanced_class_weights(train_labels)
    sample_counts = {
        "train": len(train_files),
        "val": len(val_files),
        "test": len(test_files),
    }

    metadata_summary: Dict[str, Any] = {
        "modality": "audio",
        "normalization_mode": normalization_mode,
        "split_strategy": "connected_components_subject_and_clip",
        "identity_independent_valid": integrity["identity_independent_valid"],
        "overlapping_subjects": integrity["overlapping_subjects"],
        "overlapping_clips": integrity["overlapping_clips"],
        "class_weights": class_weights,
        "split_counts": sample_counts,
        "sample_counts": sample_counts,
        "manifest_split_counts": integrity["split_counts"],
        "identity_counts": integrity["identity_counts"],
        "class_distribution": _build_split_class_distribution(
            train_labels, val_labels, test_labels
        ),
        "manifest_class_distribution": integrity["class_distribution"],
        "total_samples": total_items,
        "manifest_records": len(audio_records),
    }
    return train_ds, val_ds, test_ds, metadata_summary
