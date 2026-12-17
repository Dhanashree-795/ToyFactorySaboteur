# The Toy Factory Saboteur

Real-time, defect-label-free industrial visual inspection system built with DINOv2-S, OpenCV, FastAPI, SQLite, and vanilla HTML/CSS/JS.

## Project Status

Initial project scaffold created. AI pipeline and frontend implementation pending approval.

## Architecture Overview

- `config.py` — Centralized model, preprocessing, scoring, and runtime path settings.
- `preprocess.py` — ROI cropping, glare detection, LAB + CLAHE illumination normalization, and tensor preparation.
- `engine_dinov2.py` — Frozen DINOv2-S (`vit_small_patch14_dinov2`) multi-layer feature extractor (blocks 8 & 11), 8-orientation rotation augmentation, normal memory bank, and hold-out threshold calibration.
- `postprocess.py` — Patch similarity to anomaly heatmap, bounding box localization, severity grading, and `PASS` / `REJECT` / `OOD` verdict logic.
- `audit_db.py` — SQLite persistence for inspection logs, calibration metadata, and verdicts.
- `main.py` — FastAPI application serving inspection/calibration endpoints and static frontend assets.
- `benchmark.py` — Latency, memory, and throughput profiling harness.
- `frontend/` — Decoupled HTML/CSS/JS operator dashboard.
- `tests/` — Unit and integration test suite.

## Setup & Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# Linux / macOS
source .venv/bin/activate
```

Install PyTorch (choose CUDA or CPU build as appropriate, then install remaining dependencies):

```bash
# CPU-only example
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Or CUDA 12.1 example (if NVIDIA GPU is available)
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

> **Note:** Running `timm` with `pretrained=True` will download `vit_small_patch14_dinov2` weights on first run. Ensure network access or pre-cache weights before running offline.
