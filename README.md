# The Toy Factory Saboteur

Real-time, defect-label-free industrial visual inspection system built with DINOv2-S, OpenCV, FastAPI, SQLite, and vanilla HTML/CSS/JS.

## Project Overview

The Toy Factory Saboteur learns what a normal product looks like from approximately 15 seconds of defect-free images and inspects incoming frames without requiring labeled defect training data.

Planned capabilities:
- **Zero-defect-label enrollment:** Build a normal feature memory bank using frozen DINOv2-S (`vit_small_patch14_dinov2`) multi-layer patch embeddings (blocks 8 & 11) at `336x336`.
- **Rotation tolerance:** 8-orientation augmentation during normal-sample enrollment.
- **Illumination & glare handling:** ROI cropping, LAB color space conversion, CLAHE luminance normalization, and specular glare detection.
- **Defect localization & grading:** Anomaly heatmaps, bounding boxes, severity grading, and `PASS` / `REJECT` / `OOD` verdicts calibrated via held-out normal samples.
- **Auditability:** SQLite inspection history and a decoupled FastAPI + HTML/CSS/JS operator dashboard.

## Prerequisites

- **Python:** 3.10–3.12 (verified on Python 3.12.10)
- **pip:** Package installer for Python
- **Hardware:**
  - Multi-core CPU (CUDA-capable NVIDIA GPU optional; automatic CPU fallback is supported)
  - 16 GB system RAM recommended (ensure sufficient free memory before loading DINOv2-S and the memory bank)

## Virtual Environment Setup & Activation

Create the virtual environment if it does not already exist:

```powershell
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Windows (Command Prompt)
.venv\Scripts\activate.bat
```

```bash
# Linux / macOS
source .venv/bin/activate
```

## Dependency Installation

With `.venv` activated, install PyTorch first (choose CPU or CUDA build), then install the remaining dependencies:

```powershell
# Option A: CPU-only PyTorch (use this if no NVIDIA GPU/CUDA is available)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Option B: CUDA 12.1 PyTorch (only if an NVIDIA GPU with CUDA drivers is installed)
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install remaining project dependencies
pip install -r requirements.txt
```

Verify the environment setup:

```powershell
python check_environment.py
```

> **Note on Model Weights:** Pretrained `vit_small_patch14_dinov2` weights are **not** bundled or downloaded during setup. They will only be fetched by `timm` once the AI pipeline is implemented and run.

## Running the Application (Once Implemented)

After the backend and AI modules are implemented:

```powershell
# 1. Verify environment & dependencies
python check_environment.py

# 2. Start the FastAPI inspection server
uvicorn main:app --host 127.0.0.1 --port 8000 --reload

# 3. Run unit & integration tests
pytest

# 4. Run hardware latency & memory benchmarks
python benchmark.py
```

Then open `http://127.0.0.1:8000` in your browser.

## Project Structure

```text
ToyFactorySaboteur/
├── .venv/                  # Local Python virtual environment (gitignored)
├── frontend/               # Decoupled operator dashboard
│   ├── index.html          # UI shell
│   ├── style.css           # Dashboard styles
│   └── app.js              # Client-side API & canvas controller
├── tests/                  # Test suite
│   └── __init__.py
├── audit_db.py             # SQLite inspection log & calibration storage
├── benchmark.py            # Latency, memory, and throughput profiler
├── check_environment.py    # Environment & dependency verification script
├── config.py               # Centralized model, preprocessing, and scoring config
├── engine_dinov2.py        # DINOv2-S feature extractor & memory bank engine
├── main.py                 # FastAPI backend entrypoint
├── postprocess.py          # Heatmaps, bounding boxes, severity & verdicts
├── preprocess.py           # ROI cropping, LAB/CLAHE, and glare detection
├── README.md               # Project documentation
├── requirements.txt        # Pinned dependency constraints
└── .gitignore              # Git ignore rules
```
