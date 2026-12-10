"""Loader for real experiment metrics, metadata, training histories, and plots."""
import csv
import json
import logging
import os
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


def _read_json_safe(path: str) -> Optional[Dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {"data": data}
    except Exception as exc:
        logger.warning("Failed to parse JSON at %s: %s", path, exc)
        return None


def _read_csv_safe(path: str) -> List[Dict[str, Any]]:
    if not path or not os.path.isfile(path):
        return []
    rows: List[Dict[str, Any]] = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if row:
                    rows.append(dict(row))
    except Exception as exc:
        logger.warning("Failed to parse CSV at %s: %s", path, exc)
    return rows


def _collect_plots(directory: str, url_prefix: str, base_root: str) -> List[Dict[str, str]]:
    plots: List[Dict[str, str]] = []
    if not directory or not os.path.isdir(directory):
        return plots
    for root, _, files in os.walk(directory):
        for fname in sorted(files):
            if fname.lower().endswith(".png"):
                full_path = os.path.join(root, fname)
                rel = os.path.relpath(full_path, base_root).replace("\\", "/")
                plots.append(
                    {
                        "filename": fname,
                        "name": fname.replace("_", " ").replace(".png", "").title(),
                        "url": f"{url_prefix}/{rel}",
                        "relative_path": rel,
                    }
                )
    return plots


def _normalize_summary_metrics(
    metrics: Optional[Dict[str, Any]],
    metadata: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Extracts standard display fields from real metrics/metadata without fabricating values."""
    if not metrics and not metadata:
        return {}
    m = metrics or {}
    meta = metadata or {}

    def _pick(*sources_and_keys):
        for src, key in sources_and_keys:
            if isinstance(src, dict) and src.get(key) is not None:
                return src.get(key)
        return None

    return {
        "accuracy": _pick((m, "accuracy")),
        "precision": _pick((m, "precision")),
        "recall": _pick((m, "recall")),
        "f1_score": _pick((m, "f1_score"), (m, "f1")),
        "specificity": _pick((m, "specificity")),
        "roc_auc": _pick((m, "roc_auc"), (m, "auc")),
        "latency_ms": _pick((m, "avg_latency_ms"), (m, "latency_ms"), (meta, "avg_latency_ms")),
        "model_size_mb": _pick((m, "model_size_mb"), (m, "size_mb"), (meta, "model_size_mb")),
        "parameters": _pick((m, "parameters"), (meta, "parameters")),
        "identity_independent_valid": _pick(
            (meta, "identity_independent_valid"),
            (m, "identity_independent_valid"),
        ),
    }


def _build_experiment_entry(
    exp_id: str,
    name: str,
    source_root: str,
    exp_dir: str,
    url_prefix: str,
    metrics_path: Optional[str] = None,
    metadata_path: Optional[str] = None,
    history_path: Optional[str] = None,
    benchmark_path: Optional[str] = None,
    plot_dirs: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    metrics = _read_json_safe(metrics_path) if metrics_path else None
    metadata = _read_json_safe(metadata_path) if metadata_path else None
    history = _read_csv_safe(history_path) if history_path else []
    benchmark = _read_json_safe(benchmark_path) if benchmark_path else None

    plots: List[Dict[str, str]] = []
    seen_urls = set()
    for pdir in plot_dirs or [exp_dir]:
        for plot in _collect_plots(pdir, url_prefix=url_prefix, base_root=source_root):
            if plot["url"] not in seen_urls:
                seen_urls.add(plot["url"])
                plots.append(plot)

    if metrics is None and metadata is None and not history and benchmark is None and not plots:
        return None

    mtimes = []
    for candidate in (metrics_path, metadata_path, history_path, benchmark_path):
        if candidate and os.path.isfile(candidate):
            mtimes.append(os.path.getmtime(candidate))
    latest_mtime = max(mtimes) if mtimes else (os.path.getmtime(exp_dir) if os.path.exists(exp_dir) else 0.0)

    has_evaluation = metrics is not None
    summary = _normalize_summary_metrics(metrics, metadata)
    branch = (metadata or {}).get("branch_name") or (metrics or {}).get("branch_name")

    note = None
    if not has_evaluation:
        if history:
            note = (
                f"Training history only ({len(history)} epoch(s) logged); "
                "no full evaluation metrics.json available."
            )
        else:
            note = "Partial artifacts only; no full evaluation metrics.json available."

    return {
        "exp_id": exp_id,
        "name": name,
        "branch": branch,
        "has_evaluation": has_evaluation,
        "has_metadata": metadata is not None,
        "has_training_history": len(history) > 0,
        "epochs_logged": len(history),
        "plot_count": len(plots),
        "updated_timestamp": latest_mtime,
        "note": note,
        "summary_metrics": summary,
        "_detail": {
            "available": True,
            "exp_id": exp_id,
            "name": name,
            "branch": branch,
            "has_evaluation": has_evaluation,
            "metrics": metrics,
            "summary_metrics": summary,
            "metadata": metadata,
            "benchmark": benchmark,
            "training_history": history,
            "plots": plots,
            "note": note,
        },
    }


def _scan_all_experiments(project_root: str) -> List[Dict[str, Any]]:
    abs_root = os.path.abspath(project_root)
    entries: List[Dict[str, Any]] = []

    # 1. Scan experiments/<exp_dir> (and nested evaluation dirs if present)
    experiments_dir = os.path.join(abs_root, "experiments")
    if os.path.isdir(experiments_dir):
        for item in sorted(os.listdir(experiments_dir)):
            item_path = os.path.join(experiments_dir, item)
            if not os.path.isdir(item_path):
                continue

            eval_sub = os.path.join(item_path, "evaluation")
            metrics_p = (
                os.path.join(item_path, "metrics.json")
                if os.path.isfile(os.path.join(item_path, "metrics.json"))
                else os.path.join(eval_sub, "metrics.json")
            )
            meta_p = (
                os.path.join(item_path, "experiment_metadata.json")
                if os.path.isfile(os.path.join(item_path, "experiment_metadata.json"))
                else os.path.join(eval_sub, "experiment_metadata.json")
            )
            hist_p = (
                os.path.join(item_path, "training_history.csv")
                if os.path.isfile(os.path.join(item_path, "training_history.csv"))
                else os.path.join(item_path, "logs", "training_history.csv")
            )
            bench_p = os.path.join(item_path, "benchmark_results.json")

            entry = _build_experiment_entry(
                exp_id=item,
                name=item,
                source_root=experiments_dir,
                exp_dir=item_path,
                url_prefix="/experiments",
                metrics_path=metrics_p,
                metadata_path=meta_p,
                history_path=hist_p,
                benchmark_path=bench_p,
                plot_dirs=[item_path],
            )
            if entry:
                entries.append(entry)

    # 2. Scan outputs/ (evaluation, logs, benchmark)
    outputs_dir = os.path.join(abs_root, "outputs")
    if os.path.isdir(outputs_dir):
        eval_dir = os.path.join(outputs_dir, "evaluation")
        bench_dir = os.path.join(outputs_dir, "benchmark")
        logs_dir = os.path.join(outputs_dir, "logs")

        outputs_entry = _build_experiment_entry(
            exp_id="outputs_baseline",
            name="Outputs / Baseline Run",
            source_root=outputs_dir,
            exp_dir=outputs_dir,
            url_prefix="/outputs",
            metrics_path=os.path.join(eval_dir, "metrics.json"),
            metadata_path=os.path.join(eval_dir, "experiment_metadata.json"),
            history_path=os.path.join(logs_dir, "training_history.csv"),
            benchmark_path=os.path.join(bench_dir, "benchmark_results.json"),
            plot_dirs=[eval_dir, bench_dir],
        )
        if outputs_entry:
            entries.append(outputs_entry)

    # Sort: evaluated experiments first, then newest modification timestamp
    entries.sort(
        key=lambda e: (1 if e["has_evaluation"] else 0, e["updated_timestamp"]),
        reverse=True,
    )
    return entries


def list_experiments(project_root: str) -> List[Dict[str, Any]]:
    """Lists real experiments discovered in ``experiments/`` and ``outputs/``.

    Never fabricates metrics; returns ``[]`` when no real artifacts exist.
    """
    entries = _scan_all_experiments(project_root)
    return [
        {k: v for k, v in entry.items() if k != "_detail"}
        for entry in entries
    ]


def load_experiment_details(
    project_root: str,
    exp_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Loads full details for ``exp_id`` (or the latest experiment if omitted).

    Returns ``available: False`` when no experiments exist or ``exp_id`` is not found.
    """
    entries = _scan_all_experiments(project_root)
    if not entries:
        return {
            "available": False,
            "has_evaluation": False,
            "exp_id": exp_id,
            "metrics": None,
            "summary_metrics": {},
            "metadata": None,
            "benchmark": None,
            "training_history": [],
            "plots": [],
            "message": "No real evaluation experiments or training histories found.",
        }

    if exp_id is None:
        return dict(entries[0]["_detail"])

    for entry in entries:
        if entry["exp_id"] == exp_id:
            return dict(entry["_detail"])

    return {
        "available": False,
        "has_evaluation": False,
        "exp_id": exp_id,
        "metrics": None,
        "summary_metrics": {},
        "metadata": None,
        "benchmark": None,
        "training_history": [],
        "plots": [],
        "message": f"Experiment '{exp_id}' not found.",
    }
