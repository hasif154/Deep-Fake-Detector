# Hybrid Deepfake Detection using Transfer Learning (Deep-Fake-Detector)

The project aim is to identify deepfake videos and images circulated over the internet in the AI era using transfer learning and forensic uncertainty analysis.

## Project Structure

- `deepfake-detector/`: Contains the implementation codebase.
  - `common/`: Configuration loaders, logging setups, and utility helpers.
  - `config/`: YAML files defining configuration profiles.
  - `preprocessing/`: Modules for frame extraction, face detection, crop validation, and resizing.
  - `training/`: Transfer learning model architectures (MobileNetV2, EfficientNetB0), dataset loaders, callbacks, and training pipelines.
  - `inference/`: End-to-end video and image inference engine with probability fusion and uncertainty forensic decision layer.
  - `scripts/`: Operational CLI scripts (prepare, train, evaluate, benchmark, predict).
  - `main.py`: Master Command Line Interface (CLI) controller.

## Current Progress

- **Preprocessing Pipeline (Implemented):** Automatically extracts frames, detects/crops faces using MediaPipe, validates crop quality, resizes them to 224x224, and saves them to `datasets/processed/`.
- **Model Training & Benchmarking (Implemented):** MobileNetV2 and EfficientNetB0 transfer learning architectures with dataset augmentation, video-level splitting, and comparative evaluation dashboard.
- **Inference & Forensic Decision Layer (Implemented):** End-to-end video and image prediction with dual-model probability fusion and an uncertainty-aware forensic layer (returning REAL, DEEPFAKE, or UNCERTAIN / NEEDS REVIEW).

## Getting Started

### 1. Installation
Install the required packages:
```bash
pip install -r deepfake-detector/requirements.txt
```

### 2. Dataset Preparation
Place raw videos in:
- `deepfake-detector/datasets/raw/real/`
- `deepfake-detector/datasets/raw/fake/`

Run the preprocessing pipeline:
```bash
cd deepfake-detector
python main.py prepare
```
Processed face crop images will be saved under `datasets/processed/real/` and `datasets/processed/fake/`.

### 3. Model Inference & Forensic Analysis
Run deepfake prediction on any video or image:
```bash
python main.py predict --input path/to/video.mp4 --output-json report.json
```

