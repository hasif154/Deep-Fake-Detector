"""Module for face detection using MediaPipe with OpenCV Cascade fallback."""
import logging
from typing import Tuple, Optional
import numpy as np
import cv2
import mediapipe as mp
from common.exceptions import FaceDetectionError

logger = logging.getLogger(__name__)

class FaceDetector:
    """Wraps MediaPipe Face Detection and manages the underlying resources with OpenCV fallback."""
    
    def __init__(self, min_detection_confidence: float = 0.5):
        """Initializes the Face Detection tool using MediaPipe or OpenCV fallback.
        
        Args:
            min_detection_confidence: Minimum confidence score for detection.
            
        Raises:
            FaceDetectionError: If face detector fails to initialize.
        """
        self.min_detection_confidence = min_detection_confidence
        self.use_cv2_fallback = False
        self.face_detection = None
        self.cv2_detector = None
        self.cv2_alt_detector = None
        
        try:
            mp_face_detection = None
            if hasattr(mp, "solutions") and hasattr(mp.solutions, "face_detection"):
                mp_face_detection = mp.solutions.face_detection
            else:
                try:
                    from mediapipe.python.solutions import face_detection as mp_face_detection
                except ImportError:
                    try:
                        import mediapipe.solutions.face_detection as mp_face_detection
                    except ImportError:
                        mp_face_detection = None
            
            if mp_face_detection is not None:
                self.face_detection = mp_face_detection.FaceDetection(
                    model_selection=0,
                    min_detection_confidence=self.min_detection_confidence
                )
                logger.info("MediaPipe Face Detection initialized successfully.")
            else:
                raise AttributeError("MediaPipe solutions face_detection not found.")
        except Exception as e:
            logger.warning(f"MediaPipe initialization unavailable ({e}). Falling back to OpenCV Cascade Classifier...")
            try:
                cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
                self.cv2_detector = cv2.CascadeClassifier(cascade_path)
                if self.cv2_detector.empty():
                    raise ValueError(f"Failed to load OpenCV cascade from {cascade_path}")
                alt_path = cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'
                alt_clf = cv2.CascadeClassifier(alt_path)
                if not alt_clf.empty():
                    self.cv2_alt_detector = alt_clf
                self.use_cv2_fallback = True
                logger.info("OpenCV Cascade Face Detector initialized successfully.")
            except Exception as cv2_err:
                logger.critical(f"Failed to initialize any Face Detection engine: {cv2_err}")
                raise FaceDetectionError(f"Face detector initialization error: {cv2_err}")

    def detect_largest_face(self, image: np.ndarray, min_face_size: int = 30) -> Optional[Tuple[int, int, int, int]]:
        """Detects all faces in an RGB image and returns the bounding box of the largest face.
        
        Args:
            image: RGB image represented as a NumPy array.
            min_face_size: Minimum pixel dimension (width and height) for a face to be considered.
            
        Returns:
            Optional[Tuple[int, int, int, int]]: Bounding box (xmin, ymin, width, height) in pixel coordinates,
            or None if no face is detected or matches thresholds.
        """
        if image is None or image.size == 0:
            logger.error("Invalid image provided to detect_largest_face.")
            return None

        h, w, _ = image.shape
        
        if self.use_cv2_fallback:
            try:
                gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
                faces = self.cv2_detector.detectMultiScale(
                    gray,
                    scaleFactor=1.1,
                    minNeighbors=5,
                    minSize=(min_face_size, min_face_size)
                )
                if len(faces) == 0:
                    faces = self.cv2_detector.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=3,
                        minSize=(min_face_size, min_face_size)
                    )
                if len(faces) == 0 and self.cv2_alt_detector is not None:
                    faces = self.cv2_alt_detector.detectMultiScale(
                        gray,
                        scaleFactor=1.1,
                        minNeighbors=3,
                        minSize=(min_face_size, min_face_size)
                    )
                if len(faces) == 0:
                    return None
                    
                largest_box = None
                largest_area = 0
                for (xmin, ymin, width, height) in faces:
                    xmin = max(0, int(xmin))
                    ymin = max(0, int(ymin))
                    width = min(int(width), w - xmin)
                    height = min(int(height), h - ymin)
                    area = width * height
                    if area > largest_area:
                        largest_area = area
                        largest_box = (xmin, ymin, width, height)
                return largest_box
            except Exception as e:
                logger.error(f"Error during OpenCV face detection processing: {e}")
                return None

        try:
            results = self.face_detection.process(image)
            
            if not results.detections:
                return None
                
            largest_box = None
            largest_area = 0
            
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                
                xmin = int(bbox.xmin * w)
                ymin = int(bbox.ymin * h)
                width = int(bbox.width * w)
                height = int(bbox.height * h)
                
                xmin = max(0, xmin)
                ymin = max(0, ymin)
                width = min(width, w - xmin)
                height = min(height, h - ymin)
                
                if width < min_face_size or height < min_face_size:
                    logger.debug(f"Skipped detected face below min_face_size: {width}x{height} < {min_face_size}")
                    continue
                    
                area = width * height
                if area > largest_area:
                    largest_area = area
                    largest_box = (xmin, ymin, width, height)
                    
            return largest_box
            
        except Exception as e:
            logger.error(f"Error during MediaPipe face detection processing: {e}")
            return None

    def close(self) -> None:
        """Closes resources allocated by Face Detection."""
        if hasattr(self, 'face_detection') and self.face_detection is not None:
            try:
                self.face_detection.close()
                logger.info("MediaPipe Face Detection resources released.")
            except Exception as e:
                logger.error(f"Error closing MediaPipe Face Detection: {e}")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
