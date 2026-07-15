"""Dataset preparation and loader module for deepfake detector models."""
import os
import logging
import random
from typing import Any, Dict, Tuple, List
import tensorflow as tf
from tensorflow.keras import layers
from common.exceptions import DatasetError

logger = logging.getLogger(__name__)


def scan_processed_dataset(dataset_root: str) -> Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
    """Scans the processed dataset root for real and fake face images, grouped by video.
    
    Args:
        dataset_root: Root path to the dataset directory.
        
    Returns:
        Tuple[Dict[str, List[str]], Dict[str, List[str]]]:
            real_groups: Dict mapping video name/id to list of image file paths.
            fake_groups: Dict mapping video name/id to list of image file paths.
    """
    processed_dir = os.path.join(dataset_root, "processed")
    real_dir = os.path.join(processed_dir, "real")
    fake_dir = os.path.join(processed_dir, "fake")
    
    real_groups: Dict[str, List[str]] = {}
    fake_groups: Dict[str, List[str]] = {}
    
    supported_exts = (".jpg", ".jpeg", ".png")
    
    for class_dir, groups, label_str in [(real_dir, real_groups, "real"), (fake_dir, fake_groups, "fake")]:
        if not os.path.exists(class_dir):
            logger.warning(f"Class directory not found: {class_dir}")
            continue
            
        for root, dirs, files in os.walk(class_dir):
            img_files = [os.path.join(root, f) for f in files if f.lower().endswith(supported_exts)]
            if not img_files:
                continue
                
            # If the current folder is the class directory itself (no video subfolders)
            if os.path.abspath(root) == os.path.abspath(class_dir):
                logger.warning(
                    f"Direct image files found in class directory {class_dir} instead of video subfolders. "
                    "Falling back to file-level grouping for these images."
                )
                # Group each file individually (use absolute path as the group key)
                for filepath in img_files:
                    groups[filepath] = [filepath]
            else:
                # Use the relative path from class_dir as the video group name
                rel_path = os.path.relpath(root, class_dir)
                groups[rel_path] = img_files
                
    return real_groups, fake_groups


def split_groups(
    groups: Dict[str, List[str]],
    split_ratios: Dict[str, float],
    seed: int
) -> Tuple[List[str], List[str], List[str]]:
    """Splits grouped files into Train/Validation/Test sets based on split ratios.
    
    Args:
        groups: Dict mapping group key to list of file paths.
        split_ratios: Dict with keys 'train', 'validation', 'test' summing to ~1.0.
        seed: Seed for reproducible random shuffling.
        
    Returns:
        Tuple[List[str], List[str], List[str]]: Lists of file paths for train, validation, and test splits.
    """
    group_keys = sorted(list(groups.keys()))
    if not group_keys:
        return [], [], []
        
    # Shuffling keys deterministically using a local RNG instance
    rng = random.Random(seed)
    rng.shuffle(group_keys)
    
    n_groups = len(group_keys)
    train_ratio = split_ratios.get("train", 0.7)
    val_ratio = split_ratios.get("validation", 0.15)
    
    idx_train = int(round(n_groups * train_ratio))
    idx_val = int(round(n_groups * (train_ratio + val_ratio)))
    
    # Ensure at least one group in train/val/test if possible and sizes permit
    if n_groups >= 3:
        if idx_train == 0:
            idx_train = 1
        if idx_val <= idx_train:
            idx_val = idx_train + 1
        if idx_val >= n_groups:
            idx_val = n_groups - 1
            
    train_keys = group_keys[:idx_train]
    val_keys = group_keys[idx_train:idx_val]
    test_keys = group_keys[idx_val:]
    
    train_files = []
    for k in train_keys:
        train_files.extend(groups[k])
        
    val_files = []
    for k in val_keys:
        val_files.extend(groups[k])
        
    test_files = []
    for k in test_keys:
        test_files.extend(groups[k])
        
    return train_files, val_files, test_files


def shuffle_together(files: List[str], labels: List[int], seed: int) -> Tuple[List[str], List[int]]:
    """Helper to shuffle files and labels in unison."""
    if not files:
        return [], []
    combined = list(zip(files, labels))
    rng = random.Random(seed)
    rng.shuffle(combined)
    shuffled_files, shuffled_labels = zip(*combined)
    return list(shuffled_files), list(shuffled_labels)


class AugmentationPipeline:
    """TensorFlow-native image data augmentation pipeline."""
    
    def __init__(self, aug_cfg: Dict[str, Any], seed: int):
        self.enabled = aug_cfg.get("enabled", False)
        self.aug_layers = []
        self.seed = seed
        self.brightness_delta = aug_cfg.get("random_brightness", 0.0)
        self.contrast_range = aug_cfg.get("random_contrast", None)
        
        if self.enabled:
            if aug_cfg.get("random_flip_horizontal", False):
                self.aug_layers.append(layers.RandomFlip("horizontal", seed=seed))
            if aug_cfg.get("random_flip_vertical", False):
                self.aug_layers.append(layers.RandomFlip("vertical", seed=seed))
            if aug_cfg.get("random_rotation", 0.0) > 0.0:
                self.aug_layers.append(layers.RandomRotation(factor=aug_cfg["random_rotation"], seed=seed, fill_mode="reflect"))
            if aug_cfg.get("random_zoom", 0.0) > 0.0:
                self.aug_layers.append(layers.RandomZoom(height_factor=aug_cfg["random_zoom"], width_factor=aug_cfg["random_zoom"], seed=seed, fill_mode="reflect"))

    def __call__(self, img: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        if not self.enabled:
            return img, label
            
        # Apply sequential Keras layers
        for layer in self.aug_layers:
            img = layer(img, training=True)
            
        # Apply tf.image operations for brightness and contrast
        if self.brightness_delta > 0.0:
            img = tf.image.random_brightness(img, max_delta=self.brightness_delta, seed=self.seed)
        if self.contrast_range and isinstance(self.contrast_range, list) and len(self.contrast_range) == 2:
            img = tf.image.random_contrast(img, lower=self.contrast_range[0], upper=self.contrast_range[1], seed=self.seed)
            
        # Ensure values remain in standard [0.0, 1.0] range
        img = tf.clip_by_value(img, 0.0, 1.0)
        return img, label


def load_datasets(config: Dict[str, Any]) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
    """Prepares training, validation, and testing TensorFlow datasets.
    
    Args:
        config: Combined configuration settings.
        
    Returns:
        Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]: Train, validation, and test datasets.
        
    Raises:
        DatasetError: If dataset root is missing, empty, or splitting fails.
    """
    logger.info("Initializing dataset preparation and loaders...")
    
    # 1. Resolve configuration parameters
    paths = config.get("paths", {})
    dataset_root = paths.get("dataset_root", "datasets")
    if not dataset_root:
        raise DatasetError("Missing 'dataset_root' configuration.")
        
    training_cfg = config.get("training", {})
    img_height = training_cfg.get("img_height", 224)
    img_width = training_cfg.get("img_width", 224)
    batch_size = training_cfg.get("batch_size", 32)
    split_ratios = training_cfg.get("split_ratios", {"train": 0.7, "validation": 0.15, "test": 0.15})
    
    random_seed = config.get("random_seed", 42)
    
    prep_cfg = config.get("dataset_preparation", {})
    shuffle_buffer_size = prep_cfg.get("shuffle_buffer_size", 1000)
    cache_setting = prep_cfg.get("cache", "memory")
    prefetch_setting = prep_cfg.get("prefetch", True)
    aug_cfg = prep_cfg.get("augmentation", {})
    
    # 2. Scan dataset for processed images
    real_groups, fake_groups = scan_processed_dataset(dataset_root)
    
    total_real_images = sum(len(paths) for paths in real_groups.values())
    total_fake_images = sum(len(paths) for paths in fake_groups.values())
    
    logger.info(f"Scan complete. Found {len(real_groups)} real videos ({total_real_images} frames) "
                f"and {len(fake_groups)} fake videos ({total_fake_images} frames).")
                
    if total_real_images == 0 and total_fake_images == 0:
        raise DatasetError(f"No processed face images found under dataset root '{dataset_root}/processed'. "
                           "Please check that Phase 2 preprocessing has run successfully.")
                           
    # 3. Perform stratified video-level split
    real_train, real_val, real_test = split_groups(real_groups, split_ratios, random_seed)
    fake_train, fake_val, fake_test = split_groups(fake_groups, split_ratios, random_seed)
    
    logger.info(f"Splits generated: "
                f"Train: (real: {len(real_train)}, fake: {len(fake_train)}) | "
                f"Val: (real: {len(real_val)}, fake: {len(fake_val)}) | "
                f"Test: (real: {len(real_test)}, fake: {len(fake_test)})")
                
    # 4. Merge splits and assign labels (Real = 0, Fake = 1)
    train_files = real_train + fake_train
    train_labels = [0] * len(real_train) + [1] * len(fake_train)
    
    val_files = real_val + fake_val
    val_labels = [0] * len(real_val) + [1] * len(fake_val)
    
    test_files = real_test + fake_test
    test_labels = [0] * len(real_test) + [1] * len(fake_test)
    
    # Shuffle datasets once prior to tf.data ingestion to ensure mixed classes in validation and testing
    train_files, train_labels = shuffle_together(train_files, train_labels, random_seed)
    val_files, val_labels = shuffle_together(val_files, val_labels, random_seed)
    test_files, test_labels = shuffle_together(test_files, test_labels, random_seed)
    
    # 5. Helper function for lazy image loading and resizing
    def load_and_preprocess(file_path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
        img = tf.io.read_file(file_path)
        img = tf.image.decode_jpeg(img, channels=3)
        img = tf.image.convert_image_dtype(img, tf.float32) # Scale to [0.0, 1.0]
        img = tf.image.resize(img, [img_height, img_width])
        return img, label

    # 6. Create tf.data pipelines
    def build_pipeline(files: List[str], labels: List[int], is_training: bool) -> tf.data.Dataset:
        if not files:
            # Fallback for empty splits: create a dummy dataset with expected shape
            logger.warning("Attempting to build pipeline for an empty split.")
            dummy_img = tf.zeros((img_height, img_width, 3), dtype=tf.float32)
            dummy_lbl = tf.constant(0, dtype=tf.int32)
            return tf.data.Dataset.from_tensors((dummy_img, dummy_lbl)).batch(batch_size).repeat(0)
            
        ds = tf.data.Dataset.from_tensor_slices((files, labels))
        
        # Load & Preprocess images (parallelized)
        ds = ds.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
        
        # Caching
        if cache_setting:
            if isinstance(cache_setting, str) and cache_setting.lower() == "memory":
                ds = ds.cache()
            elif isinstance(cache_setting, str):
                # cache_setting is a path to a directory/file
                ds = ds.cache(cache_setting)
            else:
                ds = ds.cache()
                
        # Shuffle (only during training)
        if is_training:
            # We shuffle with a buffer size configuration
            ds = ds.shuffle(buffer_size=shuffle_buffer_size, seed=random_seed, reshuffle_each_iteration=True)
            
            # Apply Augmentation if enabled
            aug_pipeline = AugmentationPipeline(aug_cfg, random_seed)
            if aug_pipeline.enabled:
                ds = ds.map(aug_pipeline, num_parallel_calls=tf.data.AUTOTUNE)
                
        # Batching
        ds = ds.batch(batch_size)
        
        # Prefetching
        if prefetch_setting:
            ds = ds.prefetch(tf.data.AUTOTUNE)
            
        return ds

    train_ds = build_pipeline(train_files, train_labels, is_training=True)
    val_ds = build_pipeline(val_files, val_labels, is_training=False)
    test_ds = build_pipeline(test_files, test_labels, is_training=False)
    
    logger.info("Dataset loaders successfully initialized.")
    return train_ds, val_ds, test_ds
