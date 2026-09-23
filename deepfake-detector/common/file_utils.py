"""File and path helper functions."""
import os
import logging
from typing import List
from common.exceptions import PreprocessingError

logger = logging.getLogger(__name__)

def ensure_dir(path: str) -> None:
    """Ensures a directory exists, creating it and parent directories if necessary."""
    try:
        if path:
            os.makedirs(path, exist_ok=True)
    except Exception as e:
        logger.error(f"Failed to create directory {path}: {e}")
        raise PreprocessingError(f"Could not create directory {path}: {e}")

def find_files(directory: str, extensions: List[str]) -> List[str]:
    """Recursively searches a directory for files matching specified extensions."""
    dir_path = os.path.abspath(directory)
    if not os.path.exists(dir_path):
        logger.warning(f"Search directory does not exist: {directory}")
        return []
    exts = {ext.lower().lstrip(".") for ext in extensions}
    return sorted(
        os.path.join(root, f)
        for root, _, files in os.walk(dir_path)
        for f in files
        if f.rsplit(".", 1)[-1].lower() in exts and "." in f
    )
