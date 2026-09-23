"""Module for resizing images to target dimensions."""
import cv2
import numpy as np

def resize_image(image: np.ndarray, target_width: int = 224, target_height: int = 224) -> np.ndarray:
    """Resizes an image to the target width and height using cv2.INTER_AREA."""
    if image is None or image.size == 0:
        raise ValueError("Cannot resize empty or invalid image.")
    if image.shape[0] == target_height and image.shape[1] == target_width:
        return image
    return cv2.resize(image, (target_width, target_height), interpolation=cv2.INTER_AREA)
