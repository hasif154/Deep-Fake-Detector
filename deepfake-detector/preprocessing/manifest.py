"""Dataset manifest construction, leakage-free splitting, and validation."""
import csv
import math
import os
import random
import re
from collections import defaultdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

from common.exceptions import DatasetError
from common.file_utils import ensure_dir

MANIFEST_COLUMNS: List[str] = [
    "sample_id",
    "dataset_source",
    "subject_id",
    "source_clip_id",
    "video_path",
    "audio_path",
    "has_video",
    "has_audio",
    "visual_label",
    "audio_label",
    "multimodal_label",
    "manipulation_method",
    "split",
]

_AUDIO_EXTENSIONS = (".flac", ".wav", ".mp3", ".m4a", ".ogg")
_DEFAULT_SPLIT_RATIOS: Dict[str, float] = {"train": 0.7, "val": 0.15, "test": 0.15}
_FAKEAVCELEB_CATEGORIES: Dict[str, Tuple[int, int]] = {
    "a": (0, 0),
    "realvideo-realaudio": (0, 0),
    "b": (0, 1),
    "realvideo-fakeaudio": (0, 1),
    "c": (1, 0),
    "fakevideo-realaudio": (1, 0),
    "d": (1, 1),
    "fakevideo-fakeaudio": (1, 1),
}


def _is_empty(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null"}


def _clean_str(value: Any) -> str:
    return "" if _is_empty(value) else str(value).strip()


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if _is_empty(value):
        return False
    if isinstance(value, (int, float)):
        return bool(int(value))
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    raise DatasetError(f"Invalid boolean value in manifest: {value!r}")


def _parse_optional_label(value: Any) -> Optional[int]:
    if _is_empty(value):
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        ival = int(value)
        if ival in (0, 1) and float(value) == float(ival):
            return ival
        raise DatasetError(f"Label must be 0 or 1, got {value!r}")
    text = str(value).strip().lower()
    if text in {"0", "0.0", "real", "bonafide"}:
        return 0
    if text in {"1", "1.0", "fake", "spoof"}:
        return 1
    raise DatasetError(f"Invalid label value: {value!r}")


def _normalize_records(
    records: Union[Sequence[Mapping[str, Any]], Any],
) -> List[Dict[str, Any]]:
    if hasattr(records, "to_dict") and callable(records.to_dict):
        raw_list = records.to_dict(orient="records")
    else:
        raw_list = list(records)

    normalized: List[Dict[str, Any]] = []
    for rec in raw_list:
        item = dict(rec)
        out: Dict[str, Any] = {
            "sample_id": _clean_str(item.get("sample_id")),
            "dataset_source": _clean_str(item.get("dataset_source")),
            "subject_id": _clean_str(item.get("subject_id")),
            "source_clip_id": _clean_str(item.get("source_clip_id")),
            "video_path": _clean_str(item.get("video_path")),
            "audio_path": _clean_str(item.get("audio_path")),
            "has_video": _parse_bool(item.get("has_video")),
            "has_audio": _parse_bool(item.get("has_audio")),
            "visual_label": _parse_optional_label(item.get("visual_label")),
            "audio_label": _parse_optional_label(item.get("audio_label")),
            "multimodal_label": _parse_optional_label(item.get("multimodal_label")),
            "manipulation_method": _clean_str(item.get("manipulation_method")),
            "split": _clean_str(item.get("split")),
        }
        normalized.append(out)
    return normalized


def _parse_split_ratios(
    split_ratios: Optional[Union[Mapping[str, float], Sequence[float]]],
) -> Dict[str, float]:
    if split_ratios is None:
        return dict(_DEFAULT_SPLIT_RATIOS)

    if isinstance(split_ratios, Mapping):
        train = float(split_ratios.get("train", 0.0))
        if "val" in split_ratios:
            val = float(split_ratios["val"])
        elif "validation" in split_ratios:
            val = float(split_ratios["validation"])
        else:
            val = 0.0
        test = float(split_ratios.get("test", 0.0))
    elif isinstance(split_ratios, Sequence) and not isinstance(split_ratios, (str, bytes)):
        if len(split_ratios) != 3:
            raise DatasetError(
                f"split_ratios sequence must have 3 elements (train, val, test), got {len(split_ratios)}"
            )
        train, val, test = (float(x) for x in split_ratios)
    else:
        raise DatasetError(f"Unsupported split_ratios type: {type(split_ratios).__name__}")

    if train < 0 or val < 0 or test < 0:
        raise DatasetError(f"split_ratios cannot be negative: {(train, val, test)}")
    total = train + val + test
    if total <= 0:
        raise DatasetError("split_ratios sum must be positive")
    return {
        "train": train / total,
        "val": val / total,
        "test": test / total,
    }


def _find_connected_components(records: Sequence[Mapping[str, Any]]) -> List[List[int]]:
    n = len(records)
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1

    subject_first: Dict[str, int] = {}
    clip_first: Dict[str, int] = {}

    for idx, rec in enumerate(records):
        subj = _clean_str(rec.get("subject_id"))
        clip = _clean_str(rec.get("source_clip_id"))
        if subj:
            if subj in subject_first:
                union(idx, subject_first[subj])
            else:
                subject_first[subj] = idx
        if clip:
            if clip in clip_first:
                union(idx, clip_first[clip])
            else:
                clip_first[clip] = idx

    groups: Dict[int, List[int]] = defaultdict(list)
    for idx in range(n):
        groups[find(idx)].append(idx)

    components = list(groups.values())
    components.sort(key=lambda comp: (comp[0], _clean_str(records[comp[0]].get("sample_id"))))
    return components


def assign_leakage_free_splits(
    records: Union[Sequence[Mapping[str, Any]], Any],
    split_ratios: Optional[Union[Mapping[str, float], Sequence[float]]] = None,
    seed: int = 42,
) -> List[Dict[str, Any]]:
    """Assigns train/val/test splits using connected components on subject_id and source_clip_id.

    Guarantees that neither any non-empty ``subject_id`` nor any non-empty
    ``source_clip_id`` spans more than one split.
    """
    normalized = _normalize_records(records)
    if not normalized:
        return []

    ratios = _parse_split_ratios(split_ratios)
    active_splits = [name for name in ("train", "val", "test") if ratios[name] > 0.0]
    if not active_splits:
        raise DatasetError("At least one split ratio must be positive")

    components = _find_connected_components(normalized)
    rng = random.Random(seed)
    rng.shuffle(components)

    total_records = len(normalized)
    targets = {name: ratios[name] * total_records for name in active_splits}
    counts = {name: 0 for name in active_splits}

    for comp in components:
        best_split = max(
            active_splits,
            key=lambda name: ((targets[name] - counts[name]) / targets[name], -active_splits.index(name)),
        )
        for idx in comp:
            normalized[idx]["split"] = best_split
        counts[best_split] += len(comp)

    validate_no_split_leakage(normalized)
    return normalized


def validate_no_split_leakage(
    records: Union[Sequence[Mapping[str, Any]], Any],
) -> None:
    """Validates that no non-empty subject_id or source_clip_id appears in >1 split.

    Raises:
        DatasetError: If subject-level or source-clip-level split leakage is detected.
    """
    normalized = _normalize_records(records)
    subject_splits: Dict[str, set] = defaultdict(set)
    clip_splits: Dict[str, set] = defaultdict(set)

    for rec in normalized:
        split = _clean_str(rec.get("split"))
        if not split:
            continue
        subj = _clean_str(rec.get("subject_id"))
        clip = _clean_str(rec.get("source_clip_id"))
        if subj:
            subject_splits[subj].add(split)
        if clip:
            clip_splits[clip].add(split)

    leaked_subjects = {k: sorted(v) for k, v in subject_splits.items() if len(v) > 1}
    leaked_clips = {k: sorted(v) for k, v in clip_splits.items() if len(v) > 1}

    if leaked_subjects or leaked_clips:
        details = []
        if leaked_subjects:
            details.append(f"subject_id leakage: {leaked_subjects}")
        if leaked_clips:
            details.append(f"source_clip_id leakage: {leaked_clips}")
        raise DatasetError("Split leakage detected: " + "; ".join(details))


def _index_audio_files(audio_root: str) -> Dict[str, str]:
    index: Dict[str, str] = {}
    if not audio_root or not os.path.isdir(audio_root):
        return index
    ext_set = set(_AUDIO_EXTENSIONS)
    for root, _, files in os.walk(audio_root):
        for fname in sorted(files):
            stem, ext = os.path.splitext(fname)
            if ext.lower() in ext_set and stem not in index:
                index[stem] = os.path.join(root, fname)
    return index


def _resolve_asvspoof_audio_path(
    file_id: str, audio_root: str, audio_index: Dict[str, str]
) -> str:
    stem = os.path.splitext(file_id)[0]
    if stem in audio_index:
        return audio_index[stem]
    if file_id in audio_index:
        return audio_index[file_id]

    if os.path.splitext(file_id)[1].lower() in _AUDIO_EXTENSIONS:
        candidate = os.path.join(audio_root, file_id)
        if os.path.exists(candidate):
            return candidate
        return candidate

    for ext in _AUDIO_EXTENSIONS:
        for sub in ("", "flac", "wav"):
            candidate = os.path.join(audio_root, sub, f"{file_id}{ext}") if sub else os.path.join(audio_root, f"{file_id}{ext}")
            if os.path.exists(candidate):
                return candidate
    return os.path.join(audio_root, f"{file_id}.flac")


def build_asvspoof_manifest(protocol_file: str, audio_root: str) -> List[Dict[str, Any]]:
    """Builds strictly audio-only manifest records from an ASVspoof protocol file.

    ASVspoof is never treated as paired audio-video: every record has
    ``has_video=False``, ``has_audio=True``, ``visual_label=None``, and
    ``multimodal_label=None``.
    """
    if not os.path.isfile(protocol_file):
        raise DatasetError(f"ASVspoof protocol file not found: {protocol_file}")

    audio_index = _index_audio_files(audio_root)
    records: List[Dict[str, Any]] = []

    with open(protocol_file, "r", encoding="utf-8-sig") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue

            tokens = [tok.strip() for tok in (line.split(",") if "," in line else line.split()) if tok.strip()]
            if len(tokens) < 2:
                raise DatasetError(
                    f"Malformed ASVspoof protocol line {line_num} in {protocol_file}: {raw_line!r}"
                )

            # Skip CSV header line if present
            if line_num == 1 and any(tok.lower() in {"file_id", "filename", "speaker_id", "key", "label"} for tok in tokens):
                continue

            key_idx = None
            label: Optional[int] = None
            for i in range(len(tokens) - 1, -1, -1):
                low = tokens[i].lower()
                if low == "bonafide":
                    key_idx, label = i, 0
                    break
                if low == "spoof":
                    key_idx, label = i, 1
                    break
                if low in {"0", "1"} and i == len(tokens) - 1:
                    key_idx, label = i, int(low)
                    break

            if label is None or key_idx is None:
                raise DatasetError(
                    f"Could not determine bonafide/spoof label on line {line_num} in {protocol_file}: {raw_line!r}"
                )

            if len(tokens) >= 5:
                speaker_id = "" if tokens[0] == "-" else tokens[0]
                file_id = tokens[1]
                attack_tok = tokens[3]
                manipulation = "bonafide" if (label == 0 and attack_tok == "-") else attack_tok
                if manipulation == "-":
                    manipulation = "bonafide" if label == 0 else "spoof"
            elif len(tokens) >= 3:
                speaker_id = "" if tokens[0] == "-" else tokens[0]
                file_id = tokens[1]
                manipulation = "bonafide" if label == 0 else (tokens[2] if key_idx > 2 and tokens[2] != "-" else "spoof")
            else:
                speaker_id = ""
                file_id = tokens[0]
                manipulation = "bonafide" if label == 0 else "spoof"

            file_stem = os.path.splitext(os.path.basename(file_id))[0]
            audio_path = _resolve_asvspoof_audio_path(file_id, audio_root, audio_index)

            records.append(
                {
                    "sample_id": f"asvspoof_{file_stem}",
                    "dataset_source": "asvspoof",
                    "subject_id": speaker_id,
                    "source_clip_id": file_stem,
                    "video_path": "",
                    "audio_path": audio_path,
                    "has_video": False,
                    "has_audio": True,
                    "visual_label": None,
                    "audio_label": label,
                    "multimodal_label": None,
                    "manipulation_method": manipulation,
                    "split": "",
                }
            )

    if not records:
        raise DatasetError(f"No valid ASVspoof records found in {protocol_file}")
    return records


def _resolve_fakeavceleb_path(root_dir: str, rel_path: str, extra_name: str = "") -> str:
    rel = rel_path.strip().lstrip("/\\")
    if extra_name and not os.path.splitext(rel)[1]:
        rel = os.path.join(rel, extra_name.strip())
    if os.path.isabs(rel):
        return os.path.normpath(rel)

    root_norm = os.path.normpath(root_dir)
    root_base = os.path.basename(root_norm)
    parts = re.split(r"[/\\]+", rel)
    if parts and root_base and parts[0].lower() == root_base.lower():
        stripped_rel = os.path.join(*parts[1:]) if len(parts) > 1 else ""
        candidate_stripped = os.path.join(root_norm, stripped_rel)
        if os.path.exists(candidate_stripped):
            return os.path.normpath(candidate_stripped)

    candidate = os.path.join(root_norm, rel)
    if os.path.exists(candidate):
        return os.path.normpath(candidate)

    if parts and root_base and parts[0].lower() == root_base.lower() and len(parts) > 1:
        return os.path.normpath(os.path.join(root_norm, *parts[1:]))
    return os.path.normpath(candidate)


def _derive_fakeavceleb_labels(row: Mapping[str, Any]) -> Tuple[int, int]:
    v_raw = row.get("visual_label")
    a_raw = row.get("audio_label")
    if not _is_empty(v_raw) and not _is_empty(a_raw):
        v_lbl = _parse_optional_label(v_raw)
        a_lbl = _parse_optional_label(a_raw)
        if v_lbl is not None and a_lbl is not None:
            return v_lbl, a_lbl

    for key in ("type", "category"):
        val = _clean_str(row.get(key)).lower()
        if val in _FAKEAVCELEB_CATEGORIES:
            return _FAKEAVCELEB_CATEGORIES[val]

    raise DatasetError(
        f"Could not determine visual/audio labels from FakeAVCeleb row: {dict(row)}"
    )


def build_fakeavceleb_manifest(metadata_csv: str, root_dir: str) -> List[Dict[str, Any]]:
    """Builds paired audio-video manifest records from a FakeAVCeleb metadata CSV."""
    if not os.path.isfile(metadata_csv):
        raise DatasetError(f"FakeAVCeleb metadata CSV not found: {metadata_csv}")

    records: List[Dict[str, Any]] = []
    with open(metadata_csv, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise DatasetError(f"FakeAVCeleb metadata CSV is empty: {metadata_csv}")

        for idx, row in enumerate(reader):
            visual_label, audio_label = _derive_fakeavceleb_labels(row)
            multimodal_label = 0 if (visual_label == 0 and audio_label == 0) else 1

            raw_path = ""
            for col in ("video_path", "file_path", "filepath", "rel_path", "path"):
                if not _is_empty(row.get(col)):
                    raw_path = _clean_str(row.get(col))
                    break
            extra_name = _clean_str(row.get("Unnamed: 9") or row.get("filename"))
            # Handle official FakeAVCeleb meta_data.csv where path holds filename and Unnamed: 9 holds directory
            if extra_name and os.path.splitext(raw_path)[1] and not os.path.splitext(extra_name)[1]:
                raw_path, extra_name = extra_name, raw_path

            video_path = _resolve_fakeavceleb_path(root_dir, raw_path, extra_name) if (raw_path or extra_name) else ""
            audio_path = _clean_str(row.get("audio_path"))
            if audio_path and not os.path.isabs(audio_path):
                audio_path = _resolve_fakeavceleb_path(root_dir, audio_path)

            subject_id = _clean_str(row.get("subject_id") or row.get("source"))
            if not subject_id and video_path:
                match = re.search(r"(id\d+)", video_path)
                if match:
                    subject_id = match.group(1)

            clip_stem = os.path.splitext(os.path.basename(video_path))[0] if video_path else f"clip_{idx}"
            source_clip_id = _clean_str(row.get("source_clip_id"))
            if not source_clip_id:
                source_clip_id = f"{subject_id}_{clip_stem}" if subject_id else clip_stem

            manipulation = _clean_str(
                row.get("manipulation_method") or row.get("method") or row.get("type") or row.get("category")
            )
            if not manipulation:
                manipulation = "real" if multimodal_label == 0 else "fake"

            sample_id = _clean_str(row.get("sample_id")) or f"fakeavceleb_{idx:06d}_{clip_stem}"

            records.append(
                {
                    "sample_id": sample_id,
                    "dataset_source": "fakeavceleb",
                    "subject_id": subject_id,
                    "source_clip_id": source_clip_id,
                    "video_path": video_path,
                    "audio_path": audio_path,
                    "has_video": True,
                    "has_audio": True,
                    "visual_label": visual_label,
                    "audio_label": audio_label,
                    "multimodal_label": multimodal_label,
                    "manipulation_method": manipulation,
                    "split": _clean_str(row.get("split")),
                }
            )

    if not records:
        raise DatasetError(f"No valid FakeAVCeleb records found in {metadata_csv}")
    return records


def _format_csv_row(rec: Mapping[str, Any]) -> Dict[str, Any]:
    row: Dict[str, Any] = {}
    for col in MANIFEST_COLUMNS:
        val = rec.get(col)
        if val is None:
            row[col] = ""
        elif isinstance(val, bool):
            row[col] = "True" if val else "False"
        else:
            row[col] = val
    return row


def _write_csv(records: Sequence[Mapping[str, Any]], path: str) -> str:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(_format_csv_row(rec))
    return path


def write_manifests(
    records: Union[Sequence[Mapping[str, Any]], Any],
    output_dir: str,
) -> Dict[str, str]:
    """Writes master, visual, audio, and multimodal manifest CSVs to ``output_dir``."""
    normalized = _normalize_records(records)
    ensure_dir(output_dir)

    visual_records = [
        r for r in normalized if r["has_video"] and r["visual_label"] is not None
    ]
    audio_records = [
        r for r in normalized if r["has_audio"] and r["audio_label"] is not None
    ]
    multimodal_records = [
        r
        for r in normalized
        if r["has_video"] and r["has_audio"] and r["multimodal_label"] is not None
    ]

    paths = {
        "master": _write_csv(normalized, os.path.join(output_dir, "master_manifest.csv")),
        "visual": _write_csv(visual_records, os.path.join(output_dir, "visual_manifest.csv")),
        "audio": _write_csv(audio_records, os.path.join(output_dir, "audio_manifest.csv")),
        "multimodal": _write_csv(
            multimodal_records, os.path.join(output_dir, "multimodal_manifest.csv")
        ),
    }
    return paths


def read_manifest(csv_path: str) -> List[Dict[str, Any]]:
    """Loads a manifest CSV into typed manifest records."""
    if not os.path.isfile(csv_path):
        raise DatasetError(f"Manifest file not found: {csv_path}")
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            return []
        return _normalize_records(list(reader))
