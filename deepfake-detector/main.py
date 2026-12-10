"""Main entry point CLI wrapper for Deepfake Detection pipeline."""
import os
import sys
import argparse

# Insert root to system path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from scripts.prepare_dataset import run_prepare

def main() -> None:
    """Configures subcommand parser and triggers script endpoints."""
    parser = argparse.ArgumentParser(
        description="Hybrid Deepfake Detection using Transfer Learning CLI"
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Workflow commands")
    
    # Prepare command
    prepare_parser = subparsers.add_parser(
        "prepare", 
        help="Preprocess raw videos into face crop datasets"
    )
    prepare_parser.add_argument(
        "--config-dir", 
        type=str, 
        default="config",
        help="Path to configuration split directory (default: config)"
    )
    
    # Train command
    train_parser = subparsers.add_parser(
        "train",
        help="Train the deepfake detection transfer learning model"
    )
    train_parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        help="Path to configuration split directory (default: config)"
    )
    
    # Evaluate command
    evaluate_parser = subparsers.add_parser(
        "evaluate",
        help="Evaluate the trained model on the test dataset"
    )
    evaluate_parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        help="Path to configuration split directory (default: config)"
    )
    evaluate_parser.add_argument(
        "--model-path",
        type=str,
        default=None,
        help="Path to the saved Keras model file. If None, resolves to the best model of the latest experiment."
    )
    evaluate_parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Path to dataset root directory. If None, uses the value configured in dataset.yaml."
    )
    
    # Benchmark command
    benchmark_parser = subparsers.add_parser(
        "benchmark",
        help="Compare trained backbones (MobileNetV2, EfficientNetB0) in a benchmarking dashboard"
    )
    benchmark_parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        help="Path to configuration split directory (default: config)"
    )
    benchmark_parser.add_argument(
        "--dataset-root",
        type=str,
        default=None,
        help="Path to dataset root directory. If None, uses the value configured in dataset.yaml."
    )
    benchmark_parser.add_argument(
        "--experiments-dir",
        type=str,
        default=None,
        help="Path to experiments directory containing models to scan. If None, scans experiments/ under project root."
    )
    
    # Predict command (Phase 5 & 6)
    predict_parser = subparsers.add_parser(
        "predict",
        help="Run forensic deepfake detection on an image or video file"
    )
    predict_parser.add_argument(
        "--input", "-i",
        type=str,
        required=True,
        help="Path to the video or image file to analyze."
    )
    predict_parser.add_argument(
        "--model-path", "-m",
        type=str,
        default=None,
        help="Optional path to a custom model checkpoint. If None, loads ensemble."
    )
    predict_parser.add_argument(
        "--config-dir", "-c",
        type=str,
        default="config",
        help="Path to configuration directory (default: config)"
    )
    predict_parser.add_argument(
        "--output-json", "-o",
        type=str,
        default=None,
        help="Optional path to export full forensic JSON report."
    )

    # Serve command (Phase 2 Web Dashboard)
    serve_parser = subparsers.add_parser(
        "serve",
        help="Launch the Forensic Deepfake Detection Web Dashboard"
    )
    serve_parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host address to bind (default: 127.0.0.1)"
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=5000,
        help="Port to listen on (default: 5000)"
    )
    serve_parser.add_argument(
        "--config-dir",
        type=str,
        default="config",
        help="Path to configuration directory (default: config)"
    )
    
    args = parser.parse_args()
    
    if args.command == "prepare":
        try:
            run_prepare(config_dir=args.config_dir)
        except Exception:
            sys.exit(1)
    elif args.command == "train":
        try:
            from scripts.train import run_training
            run_training(config_dir=args.config_dir)
        except Exception:
            sys.exit(1)
    elif args.command == "evaluate":
        try:
            from scripts.evaluate import run_evaluation
            run_evaluation(
                model_path=args.model_path,
                dataset_root=args.dataset_root,
                config_dir=args.config_dir
            )
        except Exception:
            sys.exit(1)
    elif args.command == "benchmark":
        try:
            from scripts.benchmark import run_benchmark
            run_benchmark(
                config_dir=args.config_dir,
                dataset_root=args.dataset_root,
                experiments_dir=args.experiments_dir
            )
        except Exception:
            sys.exit(1)
    elif args.command == "predict":
        try:
            from scripts.predict import run_predictions
            run_predictions(
                input_path=args.input,
                model_path=args.model_path,
                config_dir=args.config_dir,
                output_json=args.output_json
            )
        except Exception:
            sys.exit(1)
    elif args.command == "serve":
        try:
            from web.app import create_app
            app = create_app(config_dir=args.config_dir)
            print(f"\n  Deepfake Forensic Dashboard running at: http://{args.host}:{args.port}\n")
            app.run(host=args.host, port=args.port, debug=False)
        except Exception as exc:
            print(f"Failed to start web dashboard: {exc}", file=sys.stderr)
            sys.exit(1)
    elif args.command is None:
        parser.print_help()
    else:
        print(f"Error: Unknown command '{args.command}'")
        parser.print_help()
        sys.exit(1)

if __name__ == "__main__":
    main()

