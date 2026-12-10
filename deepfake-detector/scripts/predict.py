"""Script for running deepfake inference on single video or image files."""
import os
import sys
import json
import logging
from typing import Optional, Dict, Any

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from common import setup_logging, load_config
from inference.predict_image import predict_single_image
from inference.predict_video import predict_video_deepfake
from inference.utils import load_prediction_model, load_ensemble_models

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def print_report(result: Dict[str, Any]) -> None:
    """Formats and prints an informative forensic prediction report to stdout."""
    print("\n" + "=" * 65)
    print("       FORENSIC DEEPFAKE DETECTION REPORT (Phase 5 & 6)")
    print("=" * 65)
    print(f"Target Input:       {result.get('video_path') or result.get('image_path') or 'Input Media'}")
    print(f"Media Type:         {result.get('input_type', 'unknown').upper()}")
    print(f"Active Models:      {', '.join(result.get('active_models', list(result.get('model_probabilities', {}).keys()))) or 'None'}")
    print(f"Final Verdict:      [{result.get('verdict')}]")
    if result.get("verdict") == "UNCERTAIN / NEEDS REVIEW":
        print(f"Ambiguity Score:    {result.get('ambiguity_score', 100.0):.1f}% (Marginal / Needs Review)")
    else:
        print(f"Confidence:         {result.get('confidence', 0.0):.1f}%")
    pred_prob = result.get("prediction_probability")
    prob_str = f"{pred_prob:.4f}" if pred_prob is not None else "N/A (no face detected)"
    print(f"Visual Probability: {prob_str}")
    
    model_probs = result.get("model_probabilities", {})
    if model_probs:
        print("\nModel Probabilities:")
        for name, prob in model_probs.items():
            print(f"  - {name:<16}: {prob:.4f}")
            
    if result.get("input_type") == "video":
        meta = result.get("video_metadata", {})
        agg = result.get("aggregation", {})
        print("\nVideo Dynamics:")
        print(f"  - Total Frames:   {meta.get('total_frames')} ({meta.get('duration_seconds', 0.0):.2f}s @ {meta.get('fps', 0):.1f} FPS)")
        print(f"  - Sampled Frames: {meta.get('sampled_frames')} (step: {meta.get('frame_skip')})")
        print(f"  - Analyzed Faces: {meta.get('analyzed_faces')}")
        print(f"  - Aggregation:    {agg.get('aggregation_method')} (Top-K: {agg.get('top_k_count')})")
        print(f"  - Peak Suspicion: {agg.get('max_fused_probability', 0.0):.4f}")
        
    print(f"\nForensic Rationale:\n  {result.get('reason')}")
    print("\nScope & Integrity Disclaimer:")
    print(f"  {result.get('disclaimer')}")
    print("=" * 65 + "\n")


def run_predictions(
    input_path: str,
    model_path: Optional[str] = None,
    config_dir: str = "config",
    output_json: Optional[str] = None
) -> Dict[str, Any]:
    """Runs deepfake inference on the target file path.
    
    Args:
        input_path: Video or image file path.
        model_path: Optional single model checkpoint path.
        config_dir: Config directory path.
        output_json: Optional output filepath to save JSON results.
        
    Returns:
        Dict[str, Any]: Complete prediction report.
    """
    if not os.path.exists(input_path):
        raise FileNotFoundError(f"Input file does not exist: {input_path}")
        
    log_cfg_path = os.path.join(config_dir, "logging.yaml")
    if os.path.exists(log_cfg_path):
        setup_logging(log_cfg_path)
    config = load_config(config_dir)
    
    # Resolve custom model if provided
    loaded_models = None
    if model_path:
        logger.info(f"Custom model path provided: {model_path}")
        custom_model = load_prediction_model(model_path)
        loaded_models = {custom_model.name: custom_model}
    else:
        loaded_models = load_ensemble_models(config, project_root=project_root)
        
    ext = os.path.splitext(input_path)[1].lower()
    
    if ext in VIDEO_EXTENSIONS:
        result = predict_video_deepfake(input_path, model=loaded_models, config=config)
    elif ext in IMAGE_EXTENSIONS:
        result = predict_single_image(input_path, model=loaded_models, config=config)
        result["image_path"] = input_path
    else:
        # Default try as video, then image
        try:
            result = predict_video_deepfake(input_path, model=loaded_models, config=config)
        except Exception:
            result = predict_single_image(input_path, model=loaded_models, config=config)
            result["image_path"] = input_path
            
    print_report(result)
    
    if output_json:
        out_dir = os.path.dirname(output_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
            
        # Serialize result cleanly
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, default=str)
        logger.info(f"Forensic prediction report saved to: {output_json}")
        
    return result


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run deepfake prediction on image or video.")
    parser.add_argument("--input", "-i", type=str, required=True, help="Path to video or image file.")
    parser.add_argument("--model-path", "-m", type=str, default=None, help="Optional model checkpoint path.")
    parser.add_argument("--config-dir", "-c", type=str, default="config", help="Path to configuration directory.")
    parser.add_argument("--output-json", "-o", type=str, default=None, help="Save report to JSON file.")
    
    args = parser.parse_args()
    try:
        run_predictions(
            input_path=args.input,
            model_path=args.model_path,
            config_dir=args.config_dir,
            output_json=args.output_json
        )
    except Exception as err:
        logger.critical(f"Inference execution failed: {err}")
        sys.exit(1)

