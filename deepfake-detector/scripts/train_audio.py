"""CLI script for training and resuming EfficientNetB0_Audio on audio manifests."""
import argparse
import logging
import os
import shutil
import sys
from typing import Any, Dict, Optional

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common.config import load_config
from common.exceptions import DatasetError
from common.logger import setup_logging

logger = logging.getLogger(__name__)


def _resolve_config_dir(config_dir: str) -> str:
    abs_dir = os.path.abspath(config_dir)
    if os.path.isdir(abs_dir):
        return abs_dir
    fallback = os.path.join(project_root, config_dir)
    if os.path.isdir(fallback):
        return os.path.abspath(fallback)
    return abs_dir


def get_next_audio_experiment_dir() -> str:
    """Allocates the next auto-incrementing audio experiment directory under experiments/."""
    experiments_dir = os.path.join(project_root, "experiments")
    os.makedirs(experiments_dir, exist_ok=True)

    max_id = 0
    for item in os.listdir(experiments_dir):
        item_path = os.path.join(experiments_dir, item)
        if os.path.isdir(item_path) and item.startswith("audio_exp_"):
            try:
                exp_id = int(item[len("audio_exp_"):])
                if exp_id > max_id:
                    max_id = exp_id
            except ValueError:
                continue

    next_id = max_id + 1
    return os.path.normpath(os.path.join(experiments_dir, f"audio_exp_{next_id:03d}"))


def find_latest_audio_checkpoint_dir() -> str:
    """Finds the most recently modified audio experiment directory with a resume checkpoint."""
    experiments_dir = os.path.join(project_root, "experiments")
    if not os.path.isdir(experiments_dir):
        raise DatasetError("No experiments directory found to resume audio training from.")

    candidates = []
    for item in os.listdir(experiments_dir):
        item_path = os.path.join(experiments_dir, item)
        if not os.path.isdir(item_path):
            continue
        info_path = os.path.join(item_path, "checkpointer", "checkpoint_info.json")
        ckpt_path = os.path.join(item_path, "checkpointer", "latest_checkpoint.keras")
        if os.path.isfile(info_path) and os.path.isfile(ckpt_path):
            is_audio = item.startswith("audio_exp_")
            candidates.append((is_audio, os.path.getmtime(info_path), item_path))

    if not candidates:
        raise DatasetError(
            "No audio run with a valid resume checkpoint (latest_checkpoint.keras + "
            "checkpoint_info.json) was found in experiments/."
        )

    candidates.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
    return candidates[0][2]


def copy_configuration_files(config_dir: str, target_dir: str) -> None:
    """Copies YAML configuration files into the experiment snapshot directory."""
    os.makedirs(target_dir, exist_ok=True)
    for filename in os.listdir(config_dir):
        if filename.endswith(".yaml"):
            shutil.copy(
                os.path.join(config_dir, filename),
                os.path.normpath(os.path.join(target_dir, filename)),
            )


def run_audio_training(
    manifest_csv: str,
    config_dir: str = "config",
    alignment_csv: Optional[str] = None,
    output_dir: Optional[str] = None,
    epochs: Optional[int] = None,
    batch_size: Optional[int] = None,
    fine_tune_layers: Optional[int] = None,
    resume: bool = False,
    dataset_name: str = "asvspoof",
    dataset_version: str = "1.0",
) -> Dict[str, Any]:
    """Configures experiment directories and runs ``train_audio_model``."""
    abs_config_dir = _resolve_config_dir(config_dir)
    logging_yaml = os.path.join(abs_config_dir, "logging.yaml")
    if os.path.isfile(logging_yaml):
        setup_logging(logging_yaml)

    config = load_config(abs_config_dir)
    config.setdefault("training", {})
    config.setdefault("model", {})
    config.setdefault("paths", {})

    effective_resume = bool(resume or config["training"].get("resume", False))

    if output_dir:
        exp_dir = os.path.abspath(output_dir)
    elif effective_resume:
        exp_dir = find_latest_audio_checkpoint_dir()
    else:
        exp_dir = get_next_audio_experiment_dir()

    if effective_resume:
        snapshot_dir = os.path.join(exp_dir, "config_snapshot")
        if os.path.isdir(snapshot_dir):
            try:
                snapshot_cfg = load_config(snapshot_dir)
                snapshot_cfg.setdefault("training", {}).update(config.get("training", {}))
                snapshot_cfg.setdefault("model", {}).update(config.get("model", {}))
                if "audio" in config:
                    snapshot_cfg["audio"] = config["audio"]
                config = snapshot_cfg
            except Exception as exc:
                logger.warning(
                    "Could not load snapshot config from %s (%s); using active config.",
                    snapshot_dir,
                    exc,
                )
    else:
        os.makedirs(os.path.join(exp_dir, "config_snapshot"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "checkpointer"), exist_ok=True)
        os.makedirs(os.path.join(exp_dir, "logs"), exist_ok=True)
        copy_configuration_files(abs_config_dir, os.path.join(exp_dir, "config_snapshot"))

    if epochs is not None:
        config["training"]["epochs"] = int(epochs)
    if batch_size is not None:
        config["training"]["batch_size"] = int(batch_size)
    if fine_tune_layers is not None:
        config["model"]["fine_tune_layers"] = int(fine_tune_layers)
        config.setdefault("audio_model", {})["fine_tune_layers"] = int(fine_tune_layers)
    config["training"]["resume"] = effective_resume
    config["paths"]["outputs_root"] = exp_dir

    file_handler: Optional[logging.FileHandler] = None
    try:
        log_file_path = os.path.join(exp_dir, "logs", "deepfake_detector.log")
        os.makedirs(os.path.dirname(log_file_path), exist_ok=True)
        file_handler = logging.FileHandler(log_file_path, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(
            logging.Formatter(
                "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logging.getLogger().addHandler(file_handler)
    except Exception as exc:
        logger.warning("Could not initialize experiment file logger: %s", exc)
        file_handler = None

    from training.audio_trainer import train_audio_model

    try:
        return train_audio_model(
            config=config,
            manifest_csv=manifest_csv,
            alignment_csv=alignment_csv,
            output_dir=exp_dir,
            dataset_name=dataset_name,
            dataset_version=dataset_version,
        )
    finally:
        if file_handler is not None:
            logging.getLogger().removeHandler(file_handler)
            file_handler.close()


def build_arg_parser() -> argparse.ArgumentParser:
    """Builds the CLI argument parser for audio training."""
    parser = argparse.ArgumentParser(
        description="Train or resume EfficientNetB0_Audio on audio deepfake manifests."
    )
    parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        help="Path to configuration directory containing YAML config files.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="Path to audio_manifest.csv or master_manifest.csv.",
    )
    parser.add_argument(
        "--alignment-csv",
        type=str,
        default=None,
        help="Optional path to alignment_metadata.csv with precomputed .npy spectrograms.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Optional experiment output directory (defaults to experiments/audio_exp_XXX).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override training/evaluation batch size.",
    )
    parser.add_argument(
        "--fine-tune-layers",
        type=int,
        default=None,
        help="Number of top EfficientNetB0 layers to unfreeze for fine-tuning (0 = frozen).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from latest_checkpoint.keras in the target/latest experiment.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="asvspoof",
        help="Dataset identifier recorded in evaluation metadata.",
    )
    parser.add_argument(
        "--dataset-version",
        type=str,
        default="1.0",
        help="Dataset version string recorded in evaluation metadata.",
    )
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        result = run_audio_training(
            manifest_csv=args.manifest,
            config_dir=args.config_dir,
            alignment_csv=args.alignment_csv,
            output_dir=args.output_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            fine_tune_layers=args.fine_tune_layers,
            resume=args.resume,
            dataset_name=args.dataset_name,
            dataset_version=args.dataset_version,
        )
        logger.info(
            "Audio training finished. Checkpoint: %s",
            result.get("checkpoint_path"),
        )
    except Exception as exc:
        logger.critical("Audio training failed: %s", exc, exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
