"""Model comparative benchmarking execution engine and plotting dashboard."""
import os
import time
import json
import logging
from typing import List, Dict, Any
import numpy as np
import pandas as pd
import tensorflow as tf

# Use Agg backend for headless plotting
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from training.metrics import calculate_classification_metrics
from common.exceptions import DatasetError

logger = logging.getLogger(__name__)


def benchmark_models(
    checkpoints: List[Dict[str, Any]],
    test_dataset: tf.data.Dataset,
    config: Dict[str, Any]
) -> None:
    """Benchmarks all checkpoints, generates metric tables, and saves performance comparison plots.
    
    Args:
        checkpoints: List of scanned checkpoint dictionaries (keys: experiment, model_path, backbone, experiment_dir)
        test_dataset: TensorFlow test dataset loader split
        config: System parameters configuration
    """
    logger.info("Initializing benchmarking engine...")
    
    paths = config.get("paths", {})
    outputs_root = paths.get("outputs_root", "outputs")
    
    train_cfg = config.get("training", {})
    eval_cfg = train_cfg.get("evaluation", {})
    threshold = eval_cfg.get("threshold", 0.5)
    
    results = []
    
    # 1. Evaluate each checkpoint
    for ckpt in checkpoints:
        exp_name = ckpt["experiment"]
        model_path = ckpt["model_path"]
        backbone = ckpt["backbone"]
        
        logger.info("=" * 60)
        logger.info(f"BENCHMARKING MODEL: {exp_name} ({backbone})")
        logger.info("=" * 60)
        
        try:
            # Load model
            model = tf.keras.models.load_model(model_path)
            
            # Model statistics
            total_params = model.count_params()
            model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
            
            # Latency and prediction profiling
            logger.info("Profiling inference latency and gathering predictions...")
            
            # Warm-up (JIT compilation and memory allocation stabilization)
            for images, _ in test_dataset.take(1):
                _ = model.predict(images, verbose=0)
                
            y_true_list = []
            y_pred_list = []
            num_images = 0
            
            start_time = time.perf_counter()
            for images, labels in test_dataset:
                preds = model.predict(images, verbose=0)
                y_true_list.extend(labels.numpy())
                y_pred_list.extend(preds.squeeze(-1))
                num_images += len(images)
            end_time = time.perf_counter()
            
            total_inference_time = end_time - start_time
            avg_latency_ms = (total_inference_time / num_images) * 1000 if num_images > 0 else 0.0
            
            y_true = np.array(y_true_list)
            y_pred = np.array(y_pred_list)
            
            if len(y_true) == 0:
                raise DatasetError(f"No test images evaluated for checkpoint {exp_name}.")
                
            # Metrics
            metrics = calculate_classification_metrics(y_true, y_pred)
            
            results.append({
                "experiment": exp_name,
                "backbone": backbone,
                "accuracy": float(metrics["accuracy"]),
                "precision": float(metrics["precision"]),
                "recall": float(metrics["recall"]),
                "f1_score": float(metrics["f1_score"]),
                "auc": float(metrics["auc"]),
                "parameters": int(total_params),
                "model_size_mb": float(model_size_mb),
                "latency_ms": float(avg_latency_ms)
            })
            
            logger.info(f"Result for {exp_name}: Size={model_size_mb:.2f}MB, Params={total_params:,}, "
                        f"Latency={avg_latency_ms:.2f}ms/img, Accuracy={metrics['accuracy']:.4f}")
            
        except Exception as e:
            logger.error(f"Failed to benchmark experiment checkpoint {exp_name}: {e}", exc_info=True)
            continue
            
    if not results:
        raise DatasetError("Benchmarking completed with zero successful model evaluations.")
        
    # 2. Build comparison dataframe
    df = pd.DataFrame(results)
    
    # Resolve benchmark output directory
    benchmark_dir = os.path.join(outputs_root, "benchmark")
    os.makedirs(benchmark_dir, exist_ok=True)
    
    # 3. Export reports
    logger.info("Exporting comparative reports...")
    
    # CSV
    csv_path = os.path.join(benchmark_dir, "benchmark_results.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"CSV report saved to: {csv_path}")
    
    # JSON
    json_path = os.path.join(benchmark_dir, "benchmark_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
    logger.info(f"JSON report saved to: {json_path}")
    
    # Markdown
    md_path = os.path.join(benchmark_dir, "benchmark_results.md")
    md_table = to_markdown_table(df)
    
    # Format and save markdown
    md_content = f"""# Comparative Backbone Benchmarking Report

This comparative dashboard summarizes predictions accuracy, computational complexities, and inference speeds across all evaluated deepfake detector model backbones.

## Comparison Table
{md_table}

*Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}*
"""
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    logger.info(f"Markdown report saved to: {md_path}")
    
    # 4. Generate plots
    logger.info("Generating publication-quality benchmarking plots...")
    generate_benchmark_plots(df, benchmark_dir)
    
    logger.info(f"Benchmarking framework execution completed. All reports and plots saved under: {benchmark_dir}")


def to_markdown_table(df: pd.DataFrame) -> str:
    """Converts a pandas DataFrame to a Markdown table string without external dependencies.
    
    Args:
        df: Input pandas DataFrame.
        
    Returns:
        str: Formatted Markdown table.
    """
    headers = list(df.columns)
    display_headers = [h.replace("_", " ").title() for h in headers]
    
    # Header and separator rows
    header_row = "| " + " | ".join(display_headers) + " |"
    separator_row = "| " + " | ".join("---" for _ in headers) + " |"
    
    # Data rows
    data_rows = []
    for _, row in df.iterrows():
        cols = []
        for h in headers:
            val = row[h]
            if isinstance(val, float):
                if h in ["model_size_mb", "latency_ms"]:
                    cols.append(f"{val:.2f}")
                else:
                    cols.append(f"{val:.4f}")
            elif isinstance(val, (int, np.integer)):
                if h == "parameters":
                    cols.append(f"{val:,}")
                else:
                    cols.append(str(val))
            else:
                cols.append(str(val))
        row_str = "| " + " | ".join(cols) + " |"
        data_rows.append(row_str)
        
    return "\n".join([header_row, separator_row] + data_rows)


def generate_benchmark_plots(df: pd.DataFrame, output_dir: str) -> None:
    """Generates comparison charts comparing classification, complexity, and latency trade-offs.
    
    Args:
        df: Benchmarking results DataFrame.
        output_dir: Directory where the charts will be saved.
    """
    labels = [f"{row['experiment']}\n({row['backbone']})" for _, row in df.iterrows()]
    x = np.arange(len(df))
    
    # Plot 1: Performance Metrics Grouped Bar Chart
    plt.figure(figsize=(10, 6))
    width = 0.15
    plt.bar(x - 2*width, df["accuracy"], width, label="Accuracy", color="#1f77b4")
    plt.bar(x - width, df["precision"], width, label="Precision", color="#aec7e8")
    plt.bar(x, df["recall"], width, label="Recall", color="#ff7f0e")
    plt.bar(x + width, df["f1_score"], width, label="F1-Score", color="#ffbb78")
    plt.bar(x + 2*width, df["auc"], width, label="ROC-AUC", color="#2ca02c")
    
    plt.xlabel("Model Runs")
    plt.ylabel("Score")
    plt.title("Classification Metrics Performance Comparison")
    plt.xticks(x, labels)
    plt.ylim([0.0, 1.1])
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "metric_comparison.png"), dpi=150)
    plt.close()
    
    # Plot 2: Latency Comparison Bar Chart
    plt.figure(figsize=(8, 5))
    bars = plt.bar(x, df["latency_ms"], color="#d62728", alpha=0.8, edgecolor="black", width=0.5)
    plt.xlabel("Model Runs")
    plt.ylabel("Avg Inference Latency (ms per image)")
    plt.title("Inference Latency Comparison (Lower is Better)")
    plt.xticks(x, labels)
    plt.grid(axis="y", linestyle="--", alpha=0.5)
    
    # Add values on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width()/2.0,
            height + 0.1,
            f"{height:.2f} ms",
            ha="center",
            va="bottom",
            fontweight="bold"
        )
        
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "latency_comparison.png"), dpi=150)
    plt.close()
    
    # Plot 3: Model Parameters & File Size Comparison (Dual Axis Bar Chart)
    fig, ax1 = plt.subplots(figsize=(8, 5))
    
    color = "#9467bd"
    ax1.set_xlabel("Model Runs")
    ax1.set_ylabel("Parameters (Millions)", color=color)
    bars1 = ax1.bar(x - 0.2, df["parameters"] / 1_000_000, color=color, width=0.35, alpha=0.8, edgecolor="black", label="Params (M)")
    ax1.tick_params(axis="y", labelcolor=color)
    
    ax2 = ax1.twinx()
    color = "#8c564b"
    ax2.set_ylabel("Model Disk Size (MB)", color=color)
    bars2 = ax2.bar(x + 0.2, df["model_size_mb"], color=color, width=0.35, alpha=0.8, edgecolor="black", label="Size (MB)")
    ax2.tick_params(axis="y", labelcolor=color)
    
    plt.title("Model Computational Complexity & Size Comparison")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    fig.tight_layout()
    plt.savefig(os.path.join(output_dir, "model_complexity_comparison.png"), dpi=150)
    plt.close()
    
    # Plot 4: Speed-Accuracy Trade-off Scatter Plot (Size vs ROC-AUC)
    plt.figure(figsize=(8, 6))
    for _, row in df.iterrows():
        plt.scatter(row["model_size_mb"], row["auc"], s=150, alpha=0.8, edgecolors="black", label=f"{row['experiment']} ({row['backbone']})")
        plt.text(
            row["model_size_mb"] + 0.2,
            row["auc"],
            f"{row['experiment']}",
            ha="left",
            va="center",
            fontsize=9
        )
        
    plt.xlabel("Model Disk Size (MB) (Computational Resource Limit)")
    plt.ylabel("ROC-AUC Score (Accuracy Metric)")
    plt.title("Model Speed-Accuracy (Resource-Quality) Trade-offs")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.ylim([0.0, 1.05])
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "speed_accuracy_tradeoff.png"), dpi=150)
    plt.close()
