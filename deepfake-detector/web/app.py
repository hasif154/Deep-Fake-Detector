"""Flask web dashboard and REST API for Unified Multimodal Deepfake Detection."""
import base64
import csv
import json
import logging
import os
import shutil
import sys
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import cv2
from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from common import load_config, setup_logging
from common.exceptions import FrameExtractionError, PreprocessingError
from inference.model_registry import DISABLED_CHECKPOINT_MESSAGE, ModelRegistry
from inference.predict_image import predict_single_image
from inference.predict_video import predict_video_deepfake
from inference.utils import (
    HONEST_SCOPE_DISCLAIMER,
    PROTOTYPE_LIMITATIONS,
    inspect_configured_models,
)
from services.evaluation_loader import list_experiments, load_experiment_details
from services.media_evidence import (
    ensure_demo_av_sample,
    extract_audio_evidence,
    extract_sample_frame_overlays,
)
from services.report_builder import DEMO_MODE_NOTICE, build_forensic_report

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
ALLOWED_EXTENSIONS = IMAGE_EXTENSIONS | VIDEO_EXTENSIONS
AUDIO_INVESTIGATION_EXTENSIONS = AUDIO_EXTENSIONS | VIDEO_EXTENSIONS


def _utc_now_str() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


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


def _build_export_report(
    clean_result: Dict[str, Any],
    display_name: str,
    model_status: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Builds a structured, honest forensic JSON report matching required evidence fields."""
    return build_forensic_report(
        display_name=display_name,
        visual_result=clean_result if clean_result.get("input_type") in ("image", "video") else None,
        audio_result=clean_result if clean_result.get("input_type") == "audio" else clean_result.get("audio_analysis"),
        audio_evidence=clean_result.get("audio_evidence"),
        model_status=model_status,
        report_id=clean_result.get("id"),
        analysis_timestamp=clean_result.get("analyzed_at"),
        demo_mode=bool(clean_result.get("demo_mode", False)),
        demo_notice=clean_result.get("demo_notice"),
    )


def _run_audio_inference_safe(
    media_path: str,
    registry: ModelRegistry,
    config: Dict[str, Any],
    audio_evidence: Dict[str, Any],
) -> Dict[str, Any]:
    """Runs audio deepfake inference when available, otherwise returns honest disabled status."""
    audio_model = registry.get_audio_model()
    status_snapshot = registry.get_status()
    audio_info = status_snapshot["audio"]

    try:
        from inference.predict_audio import predict_audio_deepfake

        raw_audio = predict_audio_deepfake(media_path, model=audio_model, config=config)
        return _json_safe(dict(raw_audio))
    except ImportError:
        logger.info("inference.predict_audio not available yet; returning evidence-only status.")
    except Exception as exc:
        logger.warning("Audio inference execution failed: %s", exc)
        return {
            "input_type": "audio",
            "has_audio": bool(audio_evidence.get("has_audio", False)),
            "model_available": bool(audio_info["available"]),
            "model_status": f"Audio inference error: {exc}",
            "audio_probability": None,
            "prediction_probability": None,
            "verdict": "UNCERTAIN / NEEDS REVIEW",
            "confidence": 0.0,
            "ambiguity_score": 100.0,
            "score_label": "Audio Inference Error",
            "segments": audio_evidence.get("segments", []),
            "reason": str(exc),
            "disclaimer": HONEST_SCOPE_DISCLAIMER,
        }

    has_audio = bool(audio_evidence.get("has_audio", False))
    if not has_audio:
        return {
            "input_type": "audio",
            "has_audio": False,
            "model_available": bool(audio_info["available"]),
            "model_status": audio_info["message"],
            "audio_probability": None,
            "prediction_probability": None,
            "verdict": "UNCERTAIN / NEEDS REVIEW",
            "confidence": 0.0,
            "ambiguity_score": 100.0,
            "score_label": "No Audio Evidence",
            "segments": [],
            "reason": "No audio stream present in media.",
            "disclaimer": HONEST_SCOPE_DISCLAIMER,
        }

    return {
        "input_type": "audio",
        "has_audio": True,
        "model_available": False,
        "model_status": DISABLED_CHECKPOINT_MESSAGE,
        "audio_probability": None,
        "prediction_probability": None,
        "verdict": "MODEL UNAVAILABLE",
        "confidence": 0.0,
        "ambiguity_score": 100.0,
        "score_label": "Audio Inference Disabled",
        "segments": audio_evidence.get("segments", []),
        "reason": DISABLED_CHECKPOINT_MESSAGE,
        "disclaimer": HONEST_SCOPE_DISCLAIMER,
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

    registry = ModelRegistry(config=config, project_root=PROJECT_ROOT)
    executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="forensic_job")
    history_lock = threading.Lock()
    jobs_lock = threading.Lock()

    state: Dict[str, Any] = {
        "config": config,
        "registry": registry,
        "models": None,
        "history": [],
        "history_path": os.path.join(PROJECT_ROOT, "outputs", "history", "predictions.json"),
        "jobs": {},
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

    def get_visual_models() -> Dict[str, Any]:
        visual_model = registry.get_visual_model()
        if visual_model is None:
            raise RuntimeError(
                "No trained model checkpoints are available for inference. "
                "Ensure at least one valid .keras checkpoint exists in config/inference.yaml."
            )
        state["models"] = {"mobilenetv2": visual_model}
        return state["models"]

    def save_history_entry(entry: Dict[str, Any]) -> None:
        with history_lock:
            state["history"].insert(0, entry)
            state["history"] = state["history"][:50]
            snapshot = list(state["history"])
        try:
            os.makedirs(os.path.dirname(state["history_path"]), exist_ok=True)
            with open(state["history_path"], "w", encoding="utf-8") as f:
                json.dump(snapshot, f, indent=2)
        except Exception as exc:
            logger.warning(f"Failed to persist history: {exc}")

    def _record_history_from_result(clean_result: Dict[str, Any], display_name: str) -> None:
        pred_prob = clean_result.get("prediction_probability")
        fused_prob = clean_result.get("fused_probability")
        history_entry = {
            "id": clean_result["id"],
            "filename": display_name,
            "input_type": clean_result.get("input_type"),
            "verdict": clean_result.get("verdict"),
            "confidence": round(float(clean_result.get("confidence") or 0.0), 2),
            "ambiguity_score": round(float(clean_result.get("ambiguity_score") or 0.0), 2),
            "score_label": clean_result.get("score_label", "Confidence"),
            "prediction_probability": round(float(pred_prob), 4) if pred_prob is not None else None,
            "fused_probability": round(float(fused_prob), 4) if fused_prob is not None else 0.0,
            "active_models": clean_result.get("active_models", []),
            "model_probabilities": clean_result.get("model_probabilities", {}),
            "demo_mode": bool(clean_result.get("demo_mode", False)),
            "analyzed_at": clean_result["analyzed_at"],
        }
        save_history_entry(history_entry)

    def _update_job(job_id: str, **fields: Any) -> None:
        with jobs_lock:
            job = state["jobs"].get(job_id)
            if job is not None:
                job.update(fields)
                job["updated_at"] = _utc_now_str()

    def run_analysis(file_path: str, display_name: str) -> Dict[str, Any]:
        ext = os.path.splitext(file_path)[1].lower()
        models = get_visual_models()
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
        clean_result["analyzed_at"] = clean_result.get("analysis_timestamp") or _utc_now_str()
        clean_result["model_availability"] = _json_safe(
            inspect_configured_models(cfg, project_root=PROJECT_ROOT)
        )
        model_status = _json_safe(registry.get_status())
        clean_result["forensic_report"] = _build_export_report(
            clean_result, display_name, model_status=model_status
        )
        if preview_data_uri:
            clean_result["annotated_preview"] = preview_data_uri

        _record_history_from_result(clean_result, display_name)
        return clean_result

    def run_video_investigation(
        file_path: str,
        display_name: str,
        demo_mode: bool = False,
        media_url: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        cfg = state["config"]
        model_status = _json_safe(registry.get_status())
        visual_model = registry.get_visual_model()

        if job_id:
            _update_job(job_id, status="running", progress=15, stage="Running visual frame & face analysis...")

        if visual_model is not None:
            state["models"] = {"mobilenetv2": visual_model}
            raw_visual = predict_video_deepfake(
                file_path, model={"mobilenetv2": visual_model}, config=cfg
            )
            clean_result = _json_safe(dict(raw_visual))
        else:
            clean_result = {
                "input_type": "video",
                "analysis_timestamp": _utc_now_str(),
                "video_path": file_path,
                "model_availability": _json_safe(inspect_configured_models(cfg, project_root=PROJECT_ROOT)),
                "active_models": [],
                "ensemble_mode": False,
                "video_metadata": {
                    "fps": 0.0,
                    "total_frames": 0,
                    "duration_seconds": 0.0,
                    "sampled_frames": 0,
                    "analyzed_faces": 0,
                    "frame_skip": int(cfg.get("inference", {}).get("video", {}).get("frame_skip", 10)),
                },
                "frame_predictions": [],
                "aggregation": {},
                "model_probabilities": {},
                "fused_probability": None,
                "aggregated_visual_score": None,
                "prediction_probability": None,
                "verdict": "MODEL UNAVAILABLE",
                "confidence": 0.0,
                "ambiguity_score": 100.0,
                "uncertainty_score": 100.0,
                "score_label": "Visual Inference Disabled",
                "sampled_frames": 0,
                "detected_faces": 0,
                "reason": DISABLED_CHECKPOINT_MESSAGE,
                "limitations": list(PROTOTYPE_LIMITATIONS),
                "disclaimer": HONEST_SCOPE_DISCLAIMER,
            }

        if job_id:
            _update_job(job_id, progress=55, stage="Extracting sample frame overlays...")

        sample_frames = extract_sample_frame_overlays(
            file_path,
            frame_predictions=clean_result.get("frame_predictions"),
            max_frames=6,
        )

        if job_id:
            _update_job(job_id, progress=75, stage="Extracting audio waveform & Mel-spectrogram evidence...")

        audio_evidence = _json_safe(extract_audio_evidence(file_path, cfg))
        audio_analysis = (
            _run_audio_inference_safe(file_path, registry, cfg, audio_evidence)
            if audio_evidence.get("has_audio")
            else {
                "input_type": "audio",
                "has_audio": False,
                "model_available": bool(model_status["audio"]["available"]),
                "model_status": model_status["audio"]["message"],
                "audio_probability": None,
                "verdict": "NO AUDIO STREAM",
                "segments": [],
                "reason": "No audio stream detected in video.",
            }
        )

        clean_result["id"] = str(uuid.uuid4())[:8]
        clean_result["filename"] = display_name
        clean_result["analyzed_at"] = clean_result.get("analysis_timestamp") or _utc_now_str()
        clean_result["demo_mode"] = bool(demo_mode)
        clean_result["demo_notice"] = DEMO_MODE_NOTICE if demo_mode else None
        clean_result["media_url"] = media_url
        clean_result["model_status"] = model_status
        clean_result["sample_frames"] = sample_frames
        clean_result["audio_evidence"] = audio_evidence
        clean_result["audio_analysis"] = audio_analysis
        clean_result["has_audio"] = bool(audio_evidence.get("has_audio", False))
        clean_result["multimodal_status"] = model_status["multimodal"]
        clean_result["forensic_report"] = _build_export_report(
            clean_result, display_name, model_status=model_status
        )

        _record_history_from_result(clean_result, display_name)
        return clean_result

    def run_audio_investigation(
        file_path: str,
        display_name: str,
        demo_mode: bool = False,
        media_url: Optional[str] = None,
        job_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        cfg = state["config"]
        model_status = _json_safe(registry.get_status())

        if job_id:
            _update_job(job_id, status="running", progress=25, stage="Probing & extracting audio waveform + spectrogram...")

        audio_evidence = _json_safe(extract_audio_evidence(file_path, cfg))

        if job_id:
            _update_job(job_id, progress=65, stage="Evaluating audio branch status & aligned segments...")

        audio_result = _run_audio_inference_safe(file_path, registry, cfg, audio_evidence)

        segments = audio_result.get("segments")
        if not segments:
            segments = audio_evidence.get("segments", [])
        elif audio_evidence.get("segments") and len(segments) == len(audio_evidence["segments"]):
            # Merge frame_start/frame_end from aligned evidence if predict_audio omitted them
            merged_segments = []
            for seg_res, seg_ev in zip(segments, audio_evidence["segments"]):
                merged = dict(seg_ev)
                merged.update(seg_res)
                merged_segments.append(merged)
            segments = merged_segments

        clean_result: Dict[str, Any] = {
            "id": str(uuid.uuid4())[:8],
            "filename": display_name,
            "input_type": "audio",
            "analyzed_at": _utc_now_str(),
            "demo_mode": bool(demo_mode),
            "demo_notice": DEMO_MODE_NOTICE if demo_mode else None,
            "media_url": media_url,
            "has_audio": bool(audio_evidence.get("has_audio", False)),
            "sample_rate": audio_evidence.get("sample_rate"),
            "channels": audio_evidence.get("channels"),
            "duration_seconds": audio_evidence.get("duration_seconds", 0.0),
            "codec": audio_evidence.get("codec"),
            "waveform": audio_evidence.get("waveform", []),
            "spectrogram_image_data_uri": audio_evidence.get("spectrogram_image_data_uri"),
            "segments": segments,
            "segment_count": len(segments),
            "model_available": bool(audio_result.get("model_available", False)),
            "model_status": audio_result.get("model_status") or model_status["audio"]["message"],
            "model_availability": model_status["models"],
            "branch_status": model_status,
            "active_models": ["efficientnetb0"] if audio_result.get("model_available") else [],
            "model_probabilities": (
                {"efficientnetb0": audio_result["audio_probability"]}
                if audio_result.get("audio_probability") is not None
                else {}
            ),
            "audio_probability": audio_result.get("audio_probability"),
            "prediction_probability": audio_result.get("prediction_probability"),
            "fused_probability": audio_result.get("audio_probability"),
            "verdict": audio_result.get("verdict", "MODEL UNAVAILABLE"),
            "confidence": float(audio_result.get("confidence") or 0.0),
            "ambiguity_score": float(audio_result.get("ambiguity_score") or 100.0),
            "score_label": audio_result.get("score_label", "Audio Inference Disabled"),
            "aggregation": audio_result.get("aggregation"),
            "reason": audio_result.get("reason") or audio_evidence.get("message"),
            "multimodal_status": model_status["multimodal"],
            "audio_evidence": audio_evidence,
            "limitations": [
                "Audio branch evaluation only (visual frames are not scored in audio mode).",
                model_status["multimodal"]["message"],
            ],
            "disclaimer": audio_result.get("disclaimer", HONEST_SCOPE_DISCLAIMER),
        }
        clean_result["forensic_report"] = _build_export_report(
            clean_result, display_name, model_status=model_status
        )

        _record_history_from_result(clean_result, display_name)
        return clean_result

    def _enqueue_job(
        job_type: str,
        file_path: str,
        display_name: str,
        demo_mode: bool = False,
        media_url: Optional[str] = None,
        cleanup_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        job_id = str(uuid.uuid4())[:12]
        now_str = _utc_now_str()
        job_record: Dict[str, Any] = {
            "job_id": job_id,
            "job_type": job_type,
            "filename": display_name,
            "demo_mode": bool(demo_mode),
            "demo_notice": DEMO_MODE_NOTICE if demo_mode else None,
            "status": "queued",
            "progress": 0,
            "stage": "Queued for forensic analysis...",
            "created_at": now_str,
            "updated_at": now_str,
            "result": None,
            "error": None,
        }
        with jobs_lock:
            state["jobs"][job_id] = job_record

        def _worker() -> None:
            try:
                if job_type == "video":
                    result = run_video_investigation(
                        file_path=file_path,
                        display_name=display_name,
                        demo_mode=demo_mode,
                        media_url=media_url,
                        job_id=job_id,
                    )
                else:
                    result = run_audio_investigation(
                        file_path=file_path,
                        display_name=display_name,
                        demo_mode=demo_mode,
                        media_url=media_url,
                        job_id=job_id,
                    )
                _update_job(
                    job_id,
                    status="completed",
                    progress=100,
                    stage="Analysis complete.",
                    result=result,
                    error=None,
                )
            except Exception as exc:
                logger.exception("Background %s job %s failed", job_type, job_id)
                _update_job(
                    job_id,
                    status="failed",
                    progress=100,
                    stage="Analysis failed.",
                    result=None,
                    error=str(exc),
                )
            finally:
                if cleanup_dir and os.path.isdir(cleanup_dir):
                    try:
                        shutil.rmtree(cleanup_dir, ignore_errors=True)
                    except OSError:
                        pass

        executor.submit(_worker)
        return job_record

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/health", methods=["GET"])
    def health():
        availability = inspect_configured_models(state["config"], project_root=PROJECT_ROOT)
        available_trained = [name for name, info in availability.items() if info["available"]]
        loaded_models = list(state["models"].keys()) if state["models"] else []
        inf_cfg = state["config"].get("inference", {})
        status_snapshot = registry.get_status()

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
                "visual_face_analysis": bool(status_snapshot["visual"]["available"]),
                "audio_analysis": bool(status_snapshot["audio"]["available"]),
                "audio_evidence_extraction": True,
                "cross_modal_attention": bool(status_snapshot["multimodal"]["enabled"]),
                "grad_cam": False,
            },
            "fusion": inf_cfg.get("fusion", {}),
            "uncertainty": inf_cfg.get("uncertainty", {}),
            "video": inf_cfg.get("video", {}),
        })

    @app.route("/api/models/status", methods=["GET"])
    def models_status():
        return jsonify(_json_safe(registry.get_status()))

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
        except (PreprocessingError, FrameExtractionError, ValueError) as exc:
            logger.warning("Prediction rejected corrupt/invalid media: %s", exc)
            return jsonify({"error": str(exc)}), 400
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

    @app.route("/api/investigate/video", methods=["POST"])
    def investigate_video():
        if "file" not in request.files:
            return jsonify({"error": "No file part in request."}), 400

        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "No file selected."}), 400

        filename = secure_filename(uploaded.filename) or "upload.mp4"
        ext = os.path.splitext(filename)[1].lower()
        if ext not in VIDEO_EXTENSIONS:
            return jsonify({
                "error": f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(VIDEO_EXTENSIONS))}"
            }), 400

        temp_dir = tempfile.mkdtemp(prefix="deepfake_vid_job_")
        temp_path = os.path.join(temp_dir, filename)
        try:
            uploaded.save(temp_path)
        except Exception as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            return jsonify({"error": f"Failed to save uploaded video: {exc}"}), 500

        job = _enqueue_job(
            job_type="video",
            file_path=temp_path,
            display_name=filename,
            demo_mode=False,
            cleanup_dir=temp_dir,
        )
        return jsonify({
            "job_id": job["job_id"],
            "status": job["status"],
            "poll_url": f"/api/jobs/{job['job_id']}",
            "demo_mode": False,
        }), 202

    @app.route("/api/investigate/audio", methods=["POST"])
    def investigate_audio():
        if "file" not in request.files:
            return jsonify({"error": "No file part in request."}), 400

        uploaded = request.files["file"]
        if not uploaded or not uploaded.filename:
            return jsonify({"error": "No file selected."}), 400

        filename = secure_filename(uploaded.filename) or "upload.wav"
        ext = os.path.splitext(filename)[1].lower()
        if ext not in AUDIO_INVESTIGATION_EXTENSIONS:
            return jsonify({
                "error": (
                    f"Unsupported audio/media format '{ext}'. "
                    f"Allowed: {', '.join(sorted(AUDIO_INVESTIGATION_EXTENSIONS))}"
                )
            }), 400

        temp_dir = tempfile.mkdtemp(prefix="deepfake_aud_job_")
        temp_path = os.path.join(temp_dir, filename)
        try:
            uploaded.save(temp_path)
        except Exception as exc:
            shutil.rmtree(temp_dir, ignore_errors=True)
            return jsonify({"error": f"Failed to save uploaded audio/media: {exc}"}), 500

        job = _enqueue_job(
            job_type="audio",
            file_path=temp_path,
            display_name=filename,
            demo_mode=False,
            cleanup_dir=temp_dir,
        )
        return jsonify({
            "job_id": job["job_id"],
            "status": job["status"],
            "poll_url": f"/api/jobs/{job['job_id']}",
            "demo_mode": False,
        }), 202

    @app.route("/api/jobs/<job_id>", methods=["GET"])
    def get_job_status(job_id: str):
        with jobs_lock:
            job = state["jobs"].get(job_id)
            if job is None:
                return jsonify({"error": f"Job '{job_id}' not found."}), 404
            snapshot = dict(job)
        return jsonify(_json_safe(snapshot))

    @app.route("/api/demo/<mode>", methods=["POST"])
    def run_demo_mode(mode: str):
        normalized = mode.lower().strip()
        if normalized not in ("video", "audio"):
            return jsonify({"error": f"Unsupported demo mode '{mode}'. Use 'video' or 'audio'."}), 400

        demo_dir = os.path.join(PROJECT_ROOT, "outputs", "sample_tests")
        try:
            demo_path = ensure_demo_av_sample(demo_dir)
        except Exception as exc:
            logger.exception("Failed to prepare Demo Mode A/V sample")
            return jsonify({"error": f"Failed to prepare Demo A/V sample: {exc}"}), 500

        media_url = "/outputs/sample_tests/demo_av_sample.mp4"
        job = _enqueue_job(
            job_type=normalized,
            file_path=demo_path,
            display_name=os.path.basename(demo_path),
            demo_mode=True,
            media_url=media_url,
            cleanup_dir=None,
        )
        return jsonify({
            "job_id": job["job_id"],
            "status": job["status"],
            "poll_url": f"/api/jobs/{job['job_id']}",
            "demo_mode": True,
            "demo_notice": DEMO_MODE_NOTICE,
            "media_url": media_url,
        }), 202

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
        with history_lock:
            items = list(state["history"])
        return jsonify({"items": items})

    @app.route("/api/history/clear", methods=["POST"])
    def clear_history():
        with history_lock:
            state["history"] = []
        if os.path.exists(state["history_path"]):
            try:
                os.remove(state["history_path"])
            except OSError:
                pass
        return jsonify({"status": "cleared"})

    @app.route("/api/experiments", methods=["GET"])
    def experiments():
        exp_list = list_experiments(PROJECT_ROOT)
        latest = load_experiment_details(PROJECT_ROOT)
        return jsonify(_json_safe({
            "experiments": exp_list,
            "latest": latest,
        }))

    @app.route("/api/experiments/<exp_id>", methods=["GET"])
    def experiment_details(exp_id: str):
        details = load_experiment_details(PROJECT_ROOT, exp_id=exp_id)
        if not details.get("available"):
            return jsonify(_json_safe({
                "error": details.get("message", f"Experiment '{exp_id}' not found."),
                **details,
            })), 404
        return jsonify(_json_safe(details))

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

    @app.route("/experiments/<path:subpath>")
    def serve_experiments(subpath: str):
        experiments_root = os.path.join(PROJECT_ROOT, "experiments")
        if not os.path.isdir(experiments_root):
            return jsonify({"error": "Experiments directory not found."}), 404
        return send_from_directory(experiments_root, subpath)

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
