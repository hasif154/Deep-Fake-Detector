"""Flask web dashboard and REST API for Hybrid Deepfake Detection."""
import base64
import csv
import json
import logging
import os
import sys
import tempfile
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common import load_config, setup_logging
from inference.predict_image import predict_single_image
from inference.predict_video import predict_video_deepfake
from inference.utils import (
    HONEST_SCOPE_DISCLAIMER,
    PROTOTYPE_LIMITATIONS,
    inspect_configured_models,
    load_ensemble_models,
)

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def _json_safe(obj: Any) -> Any:
    """Recursively converts NumPy/non-JSON types into standard Python primitives."""
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def _encode_annotated_image(image_path: str, bbox: Optional[List[int]], verdict: str) -> Optional[str]:
    """Draws the detected face bounding box on the image and returns a base64 data URI."""
    try:
        img = cv2.imread(image_path)
        if img is None:
            return None

        if bbox and len(bbox) == 4:
            x, y, w, h = [int(v) for v in bbox]
            if verdict == "REAL":
                color = (129, 185, 16)  # Emerald BGR
            elif verdict == "DEEPFAKE":
                color = (68, 68, 239)   # Crimson BGR
            else:
                color = (11, 158, 245)  # Amber BGR

            cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
            label = f"{verdict}"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            y_text = max(y - 8, th + 6)
            cv2.rectangle(img, (x, y_text - th - 6), (x + tw + 10, y_text + 4), color, -1)
            cv2.putText(img, label, (x + 5, y_text), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        ok, buffer = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if not ok:
            return None
        b64 = base64.b64encode(buffer).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"
    except Exception as exc:
        logger.warning(f"Could not encode annotated image preview: {exc}")
        return None


def _build_export_report(clean_result: Dict[str, Any], display_name: str) -> Dict[str, Any]:
    """Builds a structured, honest forensic JSON report matching required evidence fields."""
    input_type = clean_result.get("input_type", "unknown")
    if input_type == "video":
        meta = clean_result.get("video_metadata", {})
        sampled_frames = meta.get("sampled_frames", 0)
        detected_faces = meta.get("analyzed_faces", 0)
        raw_frames = clean_result.get("frame_predictions", [])
        per_frame = [
            {
                "frame_number": rec.get("frame_number"),
                "timestamp_seconds": rec.get("timestamp_seconds"),
                "timestamp_str": rec.get("timestamp_str"),
                "face_detected": rec.get("face_detected"),
                "visual_probability": rec.get("fused_probability"),
                "model_probabilities": rec.get("model_probabilities", {}),
                "frame_classification": rec.get("frame_classification"),
            }
            for rec in raw_frames
        ]
    else:
        sampled_frames = 1
        detected_faces = 1 if clean_result.get("face_detected") else 0
        per_frame = [
            {
                "frame_number": 0,
                "timestamp_seconds": 0.0,
                "timestamp_str": "00:00.00",
                "face_detected": bool(clean_result.get("face_detected")),
                "visual_probability": clean_result.get("prediction_probability"),
                "model_probabilities": clean_result.get("model_probabilities", {}),
                "frame_classification": clean_result.get("verdict") if clean_result.get("face_detected") else "NO_FACE",
            }
        ]

    return {
        "report_id": clean_result.get("id"),
        "input_filename": display_name,
        "input_type": input_type,
        "analysis_timestamp": clean_result.get("analyzed_at"),
        "active_models": clean_result.get("active_models", []),
        "ensemble_mode": bool(clean_result.get("ensemble_mode", False)),
        "model_availability": clean_result.get("model_availability", {}),
        "sampled_frames": sampled_frames,
        "detected_faces": detected_faces,
        "aggregated_visual_score": clean_result.get("aggregated_visual_score"),
        "prediction_probability": clean_result.get("prediction_probability"),
        "final_verdict": clean_result.get("verdict"),
        "confidence": clean_result.get("confidence"),
        "ambiguity_score": clean_result.get("ambiguity_score"),
        "score_label": clean_result.get("score_label"),
        "per_frame_predictions": per_frame,
        "aggregation_summary": clean_result.get("aggregation"),
        "explanation": clean_result.get("reason"),
        "limitations": clean_result.get("limitations", PROTOTYPE_LIMITATIONS),
        "disclaimer": clean_result.get("disclaimer", HONEST_SCOPE_DISCLAIMER),
    }


def create_app(config_dir: str = "config") -> Flask:
    """Creates and configures the Flask application."""
    abs_config_dir = config_dir if os.path.isabs(config_dir) else os.path.join(PROJECT_ROOT, config_dir)
    log_cfg_path = os.path.join(abs_config_dir, "logging.yaml")
    if os.path.exists(log_cfg_path):
        setup_logging(log_cfg_path)

    config = load_config(abs_config_dir)

    app = Flask(
        __name__,
        template_folder=os.path.join(os.path.dirname(__file__), "templates"),
        static_folder=os.path.join(os.path.dirname(__file__), "static"),
    )
    app.config["MAX_CONTENT_LENGTH"] = 200 * 1024 * 1024  # 200 MB max upload

    state: Dict[str, Any] = {
        "config": config,
        "models": None,
        "history": [],
        "history_path": os.path.join(PROJECT_ROOT, "outputs", "history", "predictions.json"),
    }

    # Load existing scan history if present
    if os.path.exists(state["history_path"]):
        try:
            with open(state["history_path"], "r", encoding="utf-8") as f:
                loaded = json.load(f)
                if isinstance(loaded, list):
                    state["history"] = loaded[:50]
        except Exception as exc:
            logger.warning(f"Could not load prediction history: {exc}")

    def get_models():
        if state["models"] is None:
            logger.info("Loading trained model checkpoint(s) for web dashboard...")
            state["models"] = load_ensemble_models(state["config"], project_root=PROJECT_ROOT)
        return state["models"]

    def save_history_entry(entry: Dict[str, Any]) -> None:
        state["history"].insert(0, entry)
        state["history"] = state["history"][:50]
        try:
            os.makedirs(os.path.dirname(state["history_path"]), exist_ok=True)
            with open(state["history_path"], "w", encoding="utf-8") as f:
                json.dump(state["history"], f, indent=2)
        except Exception as exc:
            logger.warning(f"Failed to persist history: {exc}")

    def run_analysis(file_path: str, display_name: str) -> Dict[str, Any]:
        ext = os.path.splitext(file_path)[1].lower()
        models = get_models()
        cfg = state["config"]

        if ext in VIDEO_EXTENSIONS:
            raw_result = predict_video_deepfake(file_path, model=models, config=cfg)
            preview_data_uri = None
        elif ext in IMAGE_EXTENSIONS:
            raw_result = predict_single_image(file_path, model=models, config=cfg)
            preview_data_uri = _encode_annotated_image(
                file_path, raw_result.get("bounding_box"), raw_result.get("verdict", "UNCERTAIN / NEEDS REVIEW")
            )
        else:
            raise ValueError(f"Unsupported file extension: {ext}")

        clean_result = _json_safe(dict(raw_result))
        clean_result["id"] = str(uuid.uuid4())[:8]
        clean_result["filename"] = display_name
        clean_result["analyzed_at"] = clean_result.get("analysis_timestamp") or datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        clean_result["model_availability"] = _json_safe(
            inspect_configured_models(cfg, project_root=PROJECT_ROOT)
        )
        clean_result["forensic_report"] = _build_export_report(clean_result, display_name)
        if preview_data_uri:
            clean_result["annotated_preview"] = preview_data_uri

        # Store compact summary in history (omit heavy frame list & base64 preview)
        pred_prob = clean_result.get("prediction_probability")
        history_entry = {
            "id": clean_result["id"],
            "filename": display_name,
            "input_type": clean_result.get("input_type"),
            "verdict": clean_result.get("verdict"),
            "confidence": round(float(clean_result.get("confidence", 0.0)), 2),
            "ambiguity_score": round(float(clean_result.get("ambiguity_score", 0.0)), 2),
            "score_label": clean_result.get("score_label", "Confidence"),
            "prediction_probability": round(float(pred_prob), 4) if pred_prob is not None else None,
            "fused_probability": round(float(clean_result.get("fused_probability", 0.0)), 4),
            "active_models": clean_result.get("active_models", []),
            "model_probabilities": clean_result.get("model_probabilities", {}),
            "analyzed_at": clean_result["analyzed_at"],
        }
        save_history_entry(history_entry)
        return clean_result

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/health", methods=["GET"])
    def health():
        availability = inspect_configured_models(state["config"], project_root=PROJECT_ROOT)
        available_trained = [name for name, info in availability.items() if info["available"]]
        loaded_models = list(state["models"].keys()) if state["models"] else []
        inf_cfg = state["config"].get("inference", {})

        if len(available_trained) >= 2:
            active_mode = "ensemble"
        elif len(available_trained) == 1:
            active_mode = "single_model_visual"
        else:
            active_mode = "unavailable"

        return jsonify({
            "status": "ok" if available_trained else "degraded",
            "active_mode": active_mode,
            "models_initialized": state["models"] is not None,
            "loaded_models": loaded_models,
            "available_trained_models": available_trained,
            "model_availability": {
                name: {
                    "available": info["available"],
                    "trained": info["trained"],
                    "enabled": info["enabled"],
                    "status": info["status"],
                    "configured_path": info["configured_path"],
                }
                for name, info in availability.items()
            },
            "capabilities": {
                "visual_face_analysis": True,
                "audio_analysis": False,
                "cross_modal_attention": False,
                "grad_cam": False,
            },
            "fusion": inf_cfg.get("fusion", {}),
            "uncertainty": inf_cfg.get("uncertainty", {}),
            "video": inf_cfg.get("video", {}),
        })

    @app.route("/api/predict", methods=["POST"])
    def predict():
        if "file" not in request.files:
            return jsonify({"error": "No file part in request."}), 400

        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "No file selected."}), 400

        filename = secure_filename(uploaded.filename)
        ext = os.path.splitext(filename)[1].lower()
        if ext not in ALLOWED_EXTENSIONS:
            return jsonify({
                "error": f"Unsupported file format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
            }), 400

        temp_dir = tempfile.mkdtemp(prefix="deepfake_web_")
        temp_path = os.path.join(temp_dir, filename)
        try:
            uploaded.save(temp_path)
            result = run_analysis(temp_path, display_name=filename)
            return jsonify(result)
        except Exception as exc:
            logger.exception("Prediction failed")
            return jsonify({"error": str(exc)}), 500
        finally:
            try:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
                if os.path.exists(temp_dir):
                    os.rmdir(temp_dir)
            except OSError:
                pass

    @app.route("/api/sample/<sample_type>", methods=["POST"])
    def predict_sample(sample_type: str):
        sample_map = {
            "image": os.path.join(PROJECT_ROOT, "outputs", "sample_tests", "sample_face.jpg"),
            "video": os.path.join(PROJECT_ROOT, "outputs", "sample_tests", "sample_video.mp4"),
        }
        target_path = sample_map.get(sample_type)
        if not target_path or not os.path.exists(target_path):
            return jsonify({"error": f"Sample '{sample_type}' not found."}), 404

        try:
            result = run_analysis(target_path, display_name=os.path.basename(target_path))
            return jsonify(result)
        except Exception as exc:
            logger.exception("Sample prediction failed")
            return jsonify({"error": str(exc)}), 500

    @app.route("/api/history", methods=["GET"])
    def history():
        return jsonify({"items": state["history"]})

    @app.route("/api/history/clear", methods=["POST"])
    def clear_history():
        state["history"] = []
        if os.path.exists(state["history_path"]):
            try:
                os.remove(state["history_path"])
            except OSError:
                pass
        return jsonify({"status": "cleared"})

    @app.route("/api/metrics", methods=["GET"])
    def metrics():
        outputs_root = os.path.join(PROJECT_ROOT, "outputs")
        availability = inspect_configured_models(state["config"], project_root=PROJECT_ROOT)
        data: Dict[str, Any] = {
            "training_history": [],
            "evaluation": None,
            "benchmark": None,
            "plots": [],
            "model_availability": {
                name: {
                    "available": info["available"],
                    "trained": info["trained"],
                    "status": info["status"],
                    "configured_path": info["configured_path"],
                }
                for name, info in availability.items()
            },
        }

        # Training history CSV
        csv_path = os.path.join(outputs_root, "logs", "training_history.csv")
        if os.path.exists(csv_path):
            try:
                with open(csv_path, "r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    data["training_history"] = [row for row in reader]
            except Exception as exc:
                logger.warning(f"Failed to read training_history.csv: {exc}")

        # Evaluation metrics JSON
        eval_json = os.path.join(outputs_root, "evaluation", "metrics.json")
        if os.path.exists(eval_json):
            try:
                with open(eval_json, "r", encoding="utf-8") as f:
                    data["evaluation"] = json.load(f)
            except Exception as exc:
                logger.warning(f"Failed to read evaluation metrics.json: {exc}")

        # Benchmark JSON
        bench_json = os.path.join(outputs_root, "benchmark", "benchmark_results.json")
        if os.path.exists(bench_json):
            try:
                with open(bench_json, "r", encoding="utf-8") as f:
                    data["benchmark"] = json.load(f)
            except Exception as exc:
                logger.warning(f"Failed to read benchmark_results.json: {exc}")

        # Scan generated plots
        for sub in ("evaluation", "benchmark"):
            sub_dir = os.path.join(outputs_root, sub)
            if os.path.isdir(sub_dir):
                for fname in sorted(os.listdir(sub_dir)):
                    if fname.lower().endswith(".png"):
                        data["plots"].append({
                            "category": sub,
                            "name": fname.replace("_", " ").replace(".png", "").title(),
                            "url": f"/outputs/{sub}/{fname}",
                        })

        return jsonify(data)

    @app.route("/outputs/<path:subpath>")
    def serve_outputs(subpath: str):
        outputs_root = os.path.join(PROJECT_ROOT, "outputs")
        return send_from_directory(outputs_root, subpath)

    return app


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Launch Deepfake Detection Web Dashboard")
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--config-dir", type=str, default="config")
    args = parser.parse_args()

    application = create_app(config_dir=args.config_dir)
    print(f"\n  Deepfake Forensic Dashboard running at: http://{args.host}:{args.port}\n")
    application.run(host=args.host, port=args.port, debug=False)
