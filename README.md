# The Toy Factory Saboteur

Real-time, defect-label-free industrial visual inspection system built for **HackNorth** using a frozen DINOv2-S feature extractor, OpenCV, FastAPI, SQLite, and a decoupled vanilla HTML/CSS/JavaScript dashboard.

---

## Project Overview

Traditional visual inspection classifiers require large labeled datasets of every defect type before deployment. **The Toy Factory Saboteur** learns what a defect-free product looks like from ~15 seconds of normal frames (or uploaded normal images), builds a bounded patch-level memory bank, calibrates decision thresholds on held-out normal frames, and inspects incoming products for previously unseen anomalies—producing localized heatmaps, bounding boxes, severity grades, glare warnings, and `PASS` / `REJECT` / `OOD` verdicts.

---

## Architecture

### Inspection Pipeline

```text
Image Input (Upload / Camera)
  └─► ROI Extraction (preprocess.py: centered crop roi_center_scale=0.90 or explicit roi_box)
        └─► LAB + CLAHE & Glare Detection (preprocess.py: L>=245 glare mask, CLAHE clip=2.0, 336x336 RGB)
              └─► DINOv2-S Feature Extraction (engine_dinov2.py: frozen vit_small_patch14_dinov2, blocks 8 & 11 -> 24x24x384)
                    └─► Normal Memory Bank (memory_bank.py: L2-normalized, 256/frame & 20,000/layer caps, 20% holdout)
                          └─► Anomaly Scoring & Post-Processing (postprocess.py: top-k cosine distance, blur, min_defect_area_px=150)
                                └─► Heatmap Overlay, Bounding Boxes, Severity & PASS / REJECT / OOD Verdict
                                      └─► FastAPI + SQLite Audit Log (main.py + audit_db.py) ──► Operator Dashboard (frontend/)
```

### Module Structure

```text
ToyFactorySaboteur/
├── frontend/
│   ├── index.html          # 7-section industrial SaaS dashboard shell
│   ├── style.css           # Dark charcoal/navy theme & responsive layout
│   └── app.js              # Vanilla JS controller, camera/15s capture, canvas overlays, API client
├── tests/
│   ├── test_audit_db.py    # SQLite schema, migration, filtering, stats, CSV tests
│   ├── test_backend_api.py # FastAPI TestClient integration tests (offline dummy ViT)
│   ├── test_engine_dinov2.py
│   ├── test_memory_bank.py
│   ├── test_postprocess.py
│   └── test_preprocess.py
├── audit_db.py             # SQLite products, calibrations, inspections, stats & CSV export
├── benchmark.py            # Standalone benchmark CLI placeholder (live averages served via /api/benchmarks)
├── check_environment.py    # Python, PyTorch, OpenCV, CUDA, and dependency verification script
├── config.py               # Centralized dataclasses (ModelConfig, PreprocessConfig, ScoringConfig, AppConfig)
├── engine_dinov2.py        # Lazy-loaded frozen DINOv2-S intermediate feature extractor (CPU/CUDA auto-fallback)
├── main.py                 # FastAPI backend server, serialized inference, Swagger docs & static serving
├── memory_bank.py          # Balanced bounded memory bank + SHA-256 generation-based atomic persistence
├── postprocess.py          # Spatial anomaly maps, holdout calibration, heatmaps, boxes, severity & verdicts
├── preprocess.py           # Image validation, ROI crop, LAB glare detection, CLAHE & 336x336 tensor prep
├── requirements.txt        # Pinned dependency ranges
└── README.md
```

---

## Features

- **Zero-defect-label calibration:** Enroll normal frames via file upload or a timed 15-second camera capture workflow; reserves 20% of whole frames for threshold calibration (`MemoryBankBuilder` + `calibrate_thresholds`).
- **Multi-layer DINOv2-S representations:** Extracts CLS-stripped patch tokens (`576 × 384`) from transformer blocks 8 and 11 at `336×336` resolution.
- **Glare-aware inspection:** Detects specular highlights in LAB space (`L >= 245`) and reports `glare_percentage` and `glare_warning` separately without automatically classifying glare as a defect.
- **Localized REJECT vs. OOD separation:** Distinguishes localized anomalies (`REJECT`, even with high localized peak scores) from global distribution shifts (`OOD` when both top-$k$ and median patch scores exceed calibrated thresholds).
- **Anomaly heatmaps & bounding boxes:** Bilinear upsampling + Gaussian smoothing (`sigma=4.0`), connected-component filtering (`min_defect_area_px=150`), and severity grading (`NONE`, `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`).
- **Generation-based atomic bank persistence:** Writes `vectors.npz` and `metadata.json` with SHA-256 verification per generation before atomically swapping `CURRENT`.
- **SQLite audit log & CSV export:** Tracks products/SKUs, calibration sessions, and inspection metadata (without storing raw uploaded image binaries).
- **7-section industrial UI:** Overview Dashboard, Live Inspection, Calibration, Inspection History, Analytics & Benchmarks, System Architecture, and About.

---

## Technologies

- **AI & Computer Vision:** Python 3.12, PyTorch, torchvision, `timm` (`vit_small_patch14_dinov2` / `lvd142m`), OpenCV, NumPy, Pillow
- **Backend & Storage:** FastAPI, Uvicorn, Pydantic, SQLite (WAL mode)
- **Frontend:** Vanilla HTML5, CSS3, JavaScript (Canvas 2D + `getUserMedia`)
- **Testing:** pytest, FastAPI `TestClient`

---

## Installation Instructions (Windows)

Run in PowerShell from the repository root:

```powershell
# 1. Create virtual environment (if not already present)
python -m venv .venv

# 2. Activate virtual environment
.\.venv\Scripts\Activate.ps1

# 3. Install PyTorch (CPU-only build; use cu121 index URL instead if CUDA GPU is present)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# 4. Install remaining dependencies
pip install -r requirements.txt

# 5. Verify environment & installed versions
python check_environment.py
```

> **Note:** If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

---

## Starting the Application & Running Tests

Start the FastAPI server (serves both `/api/*` and the frontend at `/`):

```powershell
.\.venv\Scripts\uvicorn.exe main:app --host 127.0.0.1 --port 8000
```

Then open:
- **Dashboard:** http://127.0.0.1:8000
- **Interactive API Docs (Swagger):** http://127.0.0.1:8000/docs

Run the full automated test suite (runs completely offline using synthetic data and lightweight dummy models):

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Backend status, DINOv2-S initialization status, compute device, and active calibration summary |
| `GET` | `/api/stats` | SQLite inspection counts (`total`, `pass`, `reject`, `ood`) and active calibration metadata |
| `POST` | `/api/calibrate` | Multipart upload (`product_name`, `files`) — preprocesses frames, extracts DINOv2-S features, builds memory bank, calibrates holdout thresholds, and persists bank + SQLite record |
| `POST` | `/api/inspect` | Multipart upload (`file`, optional `product_name`) — runs preprocessing, DINOv2-S extraction, scoring, heatmap/box localization, and logs to SQLite (`409` if uncalibrated, `503` if model weights unavailable) |
| `GET` | `/api/history` | Paginated SQLite inspection records with optional `verdict` (`PASS`/`REJECT`/`OOD`), `search`, `limit`, and `offset` |
| `GET` | `/api/history/export` | Downloads filtered SQLite inspection audit logs as CSV |
| `GET` | `/api/benchmarks` | Observed average stage latencies (`preprocess`, `inference`, `scoring`, `total`), throughput (FPS), memory-bank size, device, and recent score trend (`null` / `"Not measured yet"` until inspections run) |
| `GET` | `/api/architecture` | Active 8-stage pipeline definition and `config.py` parameters |
| `GET` | `/` | Serves the vanilla HTML/CSS/JS frontend from `frontend/` |

---

## Screenshots

*(Add captures from your live HackNorth demo session below once recorded.)*

- Overview Dashboard — `docs/screenshots/overview.png` *(pending)*
- Live Inspection with Heatmap & Bounding Boxes — `docs/screenshots/live-inspection.png` *(pending)*
- 15-Second Normal Calibration Workflow — `docs/screenshots/calibration.png` *(pending)*

---

## Known Limitations

1. **Pretrained DINOv2-S weights are not pre-bundled:** On the first live `POST /api/calibrate` or `POST /api/inspect` call with `ModelConfig.pretrained=True`, `timm` requires internet access (or a pre-populated HuggingFace/torch hub cache) to download `vit_small_patch14_dinov2.lvd142m` weights. When offline without cached weights, the API returns HTTP `503 Service Unavailable` instead of fabricating predictions.
2. **CPU-only inference latency:** On systems without an NVIDIA CUDA GPU, DINOv2-S inference runs on CPU (`device="cpu"`), resulting in higher per-frame latency than GPU execution.
3. **8-orientation rotation augmentation:** `ModelConfig.num_rotations = 8` is defined in `config.py`, but `/api/calibrate` currently enrolls the provided/captured normal frames directly without multiplying each frame by 8 rotations during upload to keep CPU calibration responsive.
4. **Standalone `benchmark.py` CLI:** `benchmark.py` remains a stub; real observed latency metrics are collected per inspection in SQLite and served via `GET /api/benchmarks`.
5. **Dense glare trade-off:** Patches dominated by specular reflections (`L >= 245` over ≥50% of patch area) are excluded from anomaly scoring to prevent false glare rejects, meaning a physical defect completely covered by intense glare may be masked.

---

## Attribution & Acknowledgements

- **DINOv2:** Self-supervised Vision Transformer backbone (`vit_small_patch14_dinov2`, `lvd142m`) by Meta AI Research.
- **timm:** PyTorch Image Models library by Ross Wightman / Hugging Face for model loading and `forward_intermediates` extraction.
- **Core Stack:** PyTorch, OpenCV, FastAPI, Uvicorn, SQLite, and pytest.
- **Dataset Acknowledgement:** Designed for label-free normal-only enrollment; no external labeled defect dataset is bundled or required—unit and integration tests use synthetically generated images and tensors. Built for **HackNorth**.
