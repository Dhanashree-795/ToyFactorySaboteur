"""FastAPI backend entrypoint for The Toy Factory Saboteur.

Connects preprocessing, frozen DINOv2-S feature extraction, normal memory-bank
enrollment/calibration, anomaly post-processing, SQLite audit logging, and
static frontend serving under a single concurrency-safe API server.
"""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager
from pathlib import Path
import re
import threading
import time
from typing import Any, Dict, List, Optional

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from audit_db import AuditDatabase
from config import AppConfig, CONFIG
from engine_dinov2 import DINOv2EngineError, DINOv2FeatureExtractor
from memory_bank import (
    InsufficientEnrollmentDataError,
    MemoryBankBuilder,
    MemoryBankError,
    NormalMemoryBank,
)
from postprocess import (
    CalibratedThresholds,
    PostprocessError,
    calibrate_thresholds,
    compute_patch_anomaly_map,
    postprocess_anomaly,
)
from preprocess import ImageValidationError, preprocess_image


MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB per uploaded image


class EngineStatusResponse(BaseModel):
    loaded: bool
    model_name: str
    device: str
    input_size: int
    patch_size: int
    feature_layers: List[int]
    pretrained: bool


class CalibrationStatusResponse(BaseModel):
    calibrated: bool
    product_name: Optional[str] = None
    generation_id: Optional[str] = None
    num_frames_received: Optional[int] = None
    num_training_frames: Optional[int] = None
    num_holdout_frames: Optional[int] = None
    vectors_per_layer: Optional[Dict[str, int]] = None
    memory_megabytes: Optional[float] = None
    thresholds: Optional[Dict[str, float]] = None
    created_at: Optional[str] = None


class HealthResponse(BaseModel):
    status: str
    engine: EngineStatusResponse
    calibration: CalibrationStatusResponse


class StatsResponse(BaseModel):
    total: int
    pass_count: int = Field(alias="pass")
    reject_count: int = Field(alias="reject")
    ood_count: int = Field(alias="ood")
    calibration: CalibrationStatusResponse

    model_config = {"populate_by_name": True}


class BackendRuntimeState:
    """Shared application runtime state with serialized model inference."""

    def __init__(
        self,
        app_cfg: AppConfig,
        extractor: Optional[DINOv2FeatureExtractor] = None,
        audit_db: Optional[AuditDatabase] = None,
    ) -> None:
        self.cfg = app_cfg
        self.audit_db = audit_db or AuditDatabase(db_path=app_cfg.db_path)
        self.extractor = extractor or DINOv2FeatureExtractor(model_cfg=app_cfg.model)
        self.inference_lock = threading.Lock()

        self.memory_bank: Optional[NormalMemoryBank] = None
        self.thresholds: Optional[CalibratedThresholds] = None
        self.calibration_info: Optional[Dict[str, Any]] = None

    def load_persisted_calibration(self) -> None:
        """Restore the latest saved memory bank and thresholds on startup if present."""
        latest = self.audit_db.get_latest_calibration()
        if latest is None:
            return

        bank_path = Path(latest["bank_path"])
        if not bank_path.exists():
            return

        try:
            bank = NormalMemoryBank.load(
                bank_path,
                expected_model_cfg=self.cfg.model,
            )
            th = latest["thresholds"]
            thresholds = CalibratedThresholds(
                normal_reference_score=float(th["normal_reference"]),
                reject_threshold=float(th["reject"]),
                ood_threshold=float(th["ood"]),
                num_holdout_samples=int(latest["num_holdout_frames"]),
            )
        except Exception:
            self.memory_bank = None
            self.thresholds = None
            self.calibration_info = None
            return

        self.memory_bank = bank
        self.thresholds = thresholds
        self.calibration_info = latest

    def get_calibration_status(self) -> CalibrationStatusResponse:
        """Return current calibration state without inventing unconfirmed values."""
        if self.memory_bank is None or self.thresholds is None or self.calibration_info is None:
            return CalibrationStatusResponse(calibrated=False)

        stats = self.memory_bank.get_memory_stats()
        return CalibrationStatusResponse(
            calibrated=True,
            product_name=self.calibration_info.get("product_name"),
            generation_id=self.memory_bank.metadata.generation_id,
            num_frames_received=self.calibration_info.get("num_frames_received"),
            num_training_frames=self.memory_bank.metadata.num_training_frames,
            num_holdout_frames=self.memory_bank.metadata.num_holdout_frames,
            vectors_per_layer={str(k): int(v) for k, v in stats.vectors_per_layer.items()},
            memory_megabytes=round(stats.total_megabytes, 4),
            thresholds=self.thresholds.to_dict(),
            created_at=self.memory_bank.metadata.created_at,
        )


def _sanitize_sku_dir_name(product_name: str) -> str:
    """Convert an arbitrary product/SKU label into a safe directory name."""
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", product_name.strip()).strip("._-")
    return cleaned or "default"


def _decode_upload_bytes(raw_bytes: bytes, filename: str) -> np.ndarray:
    """Validate uploaded byte payload and decode it into an OpenCV numpy array."""
    if not raw_bytes:
        raise HTTPException(status_code=400, detail=f"Uploaded file '{filename}' is empty.")
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Uploaded file '{filename}' exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
        )

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if decoded is None:
        raise HTTPException(
            status_code=400,
            detail=f"Uploaded file '{filename}' is not a valid or readable image.",
        )
    return decoded


def _encode_png_data_uri(image_bgra_or_bgr: np.ndarray) -> str:
    """Encode a BGR/BGRA OpenCV array as a PNG base64 data URI."""
    ok, buf = cv2.imencode(".png", image_bgra_or_bgr)
    if not ok:
        raise RuntimeError("Failed to encode PNG overlay image.")
    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _build_visual_overlays(
    original_bgr: np.ndarray,
    enhanced_rgb: np.ndarray,
    roi_coords: Tuple[int, int, int, int],
    patch_map: np.ndarray,
    ood_threshold: float,
    glare_mask: Optional[np.ndarray],
) -> Tuple[str, str]:
    """Create full-frame aligned processed_image and transparent RGBA heatmap_image data URIs."""
    orig_h, orig_w = original_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = roi_coords
    roi_w = max(1, rx2 - rx1)
    roi_h = max(1, ry2 - ry1)

    processed_bgr = original_bgr.copy()
    enhanced_bgr = cv2.cvtColor(enhanced_rgb, cv2.COLOR_RGB2BGR)
    if enhanced_bgr.shape[:2] == (roi_h, roi_w):
        processed_bgr[ry1:ry2, rx1:rx2] = enhanced_bgr
    cv2.rectangle(processed_bgr, (rx1, ry1), (max(rx1, rx2 - 1), max(ry1, ry2 - 1)), (56, 189, 248), 2)

    # Upsample 24x24 patch scores into ROI and place into full-frame RGBA overlay.
    upsampled = cv2.resize(patch_map, (roi_w, roi_h), interpolation=cv2.INTER_CUBIC)
    upsampled = cv2.GaussianBlur(upsampled, ksize=(0, 0), sigmaX=4.0, sigmaY=4.0)
    if glare_mask is not None and glare_mask.shape[:2] == (roi_h, roi_w):
        upsampled = upsampled.copy()
        upsampled[glare_mask > 0] = 0.0

    norm_roi = np.clip(upsampled / max(ood_threshold, 1e-6), 0.0, 1.0)
    roi_u8 = (norm_roi * 255.0).astype(np.uint8)
    roi_jet = cv2.applyColorMap(roi_u8, cv2.COLORMAP_JET)
    roi_alpha = np.clip((norm_roi * 230.0) + 25.0, 0.0, 255.0).astype(np.uint8)
    if glare_mask is not None and glare_mask.shape[:2] == (roi_h, roi_w):
        roi_alpha[glare_mask > 0] = 0

    heatmap_bgra = np.zeros((orig_h, orig_w, 4), dtype=np.uint8)
    heatmap_bgra[ry1:ry2, rx1:rx2, :3] = roi_jet
    heatmap_bgra[ry1:ry2, rx1:rx2, 3] = roi_alpha

    return _encode_png_data_uri(processed_bgr), _encode_png_data_uri(heatmap_bgra)


def _calibrate_sync(
    state: BackendRuntimeState,
    product_name: str,
    decoded_frames: List[Tuple[str, np.ndarray]],
) -> Dict[str, Any]:
    """Run synchronous preprocessing, feature extraction, bank building, and calibration."""
    with state.inference_lock:
        enrolled_samples = []
        for idx, (filename, frame_arr) in enumerate(decoded_frames):
            prep = preprocess_image(
                frame_arr,
                preprocess_cfg=state.cfg.preprocess,
                model_cfg=state.cfg.model,
                input_color_space="BGR",
                add_batch_dim=True,
            )
            feat_res = state.extractor.extract_features(prep.tensor)
            enrolled_samples.append((f"{idx:04d}_{filename}", feat_res))

        builder = MemoryBankBuilder(
            model_cfg=state.cfg.model,
            scoring_cfg=state.cfg.scoring,
        )
        build_res = builder.build(enrolled_samples)
        thresholds = calibrate_thresholds(
            memory_bank=build_res.memory_bank,
            holdout_samples=build_res.holdout_samples,
            scoring_cfg=state.cfg.scoring,
        )

        bank_dir = state.cfg.memory_bank_dir / _sanitize_sku_dir_name(product_name)
        build_res.memory_bank.save(bank_dir)

        stats = build_res.memory_bank.get_memory_stats()
        generation_id = build_res.memory_bank.metadata.generation_id or ""
        device_str = str(state.extractor.device)

        state.audit_db.record_calibration(
            product_name=product_name,
            generation_id=generation_id,
            bank_path=str(bank_dir),
            num_frames_received=len(decoded_frames),
            num_training_frames=build_res.memory_bank.metadata.num_training_frames,
            num_holdout_frames=build_res.memory_bank.metadata.num_holdout_frames,
            vectors_per_layer=stats.vectors_per_layer,
            memory_megabytes=stats.total_megabytes,
            normal_reference_score=thresholds.normal_reference_score,
            reject_threshold=thresholds.reject_threshold,
            ood_threshold=thresholds.ood_threshold,
            device=device_str,
            created_at=build_res.memory_bank.metadata.created_at,
        )

        state.memory_bank = build_res.memory_bank
        state.thresholds = thresholds
        state.calibration_info = {
            "product_name": product_name,
            "generation_id": generation_id,
            "bank_path": str(bank_dir),
            "num_frames_received": len(decoded_frames),
            "num_training_frames": build_res.memory_bank.metadata.num_training_frames,
            "num_holdout_frames": build_res.memory_bank.metadata.num_holdout_frames,
            "vectors_per_layer": {str(k): int(v) for k, v in stats.vectors_per_layer.items()},
            "memory_megabytes": stats.total_megabytes,
            "thresholds": thresholds.to_dict(),
            "device": device_str,
            "created_at": build_res.memory_bank.metadata.created_at,
        }

        return {
            "calibrated": True,
            "product_name": product_name,
            "generation_id": generation_id,
            "num_frames_received": len(decoded_frames),
            "num_training_frames": build_res.memory_bank.metadata.num_training_frames,
            "num_holdout_frames": build_res.memory_bank.metadata.num_holdout_frames,
            "vectors_per_layer": {str(k): int(v) for k, v in stats.vectors_per_layer.items()},
            "memory_megabytes": round(stats.total_megabytes, 4),
            "thresholds": thresholds.to_dict(),
            "device": device_str,
            "created_at": build_res.memory_bank.metadata.created_at,
        }


def _inspect_sync(
    state: BackendRuntimeState,
    frame_arr: np.ndarray,
    requested_product: Optional[str],
) -> Dict[str, Any]:
    """Run synchronous preprocessing, feature extraction, scoring, and SQLite logging."""
    with state.inference_lock:
        if state.memory_bank is None or state.thresholds is None:
            raise HTTPException(
                status_code=409,
                detail="System is not calibrated yet. Enroll normal frames via /api/calibrate first.",
            )

        t0 = time.perf_counter()
        prep = preprocess_image(
            frame_arr,
            preprocess_cfg=state.cfg.preprocess,
            model_cfg=state.cfg.model,
            input_color_space="BGR",
            add_batch_dim=True,
        )
        t1 = time.perf_counter()

        feat_res = state.extractor.extract_features(prep.tensor)
        t2 = time.perf_counter()

        anomaly = postprocess_anomaly(
            features=feat_res,
            memory_bank=state.memory_bank,
            thresholds=state.thresholds,
            roi_coords=prep.roi_coords,
            roi_shape=prep.roi_bgr.shape[:2],
            glare=prep.glare,
            scoring_cfg=state.cfg.scoring,
        )
        patch_map, _ = compute_patch_anomaly_map(
            features=feat_res,
            memory_bank=state.memory_bank,
            glare_mask=prep.glare.glare_mask,
            scoring_cfg=state.cfg.scoring,
        )
        processed_uri, heatmap_uri = _build_visual_overlays(
            original_bgr=prep.original_bgr,
            enhanced_rgb=prep.enhanced_rgb,
            roi_coords=prep.roi_coords,
            patch_map=patch_map,
            ood_threshold=state.thresholds.ood_threshold,
            glare_mask=prep.glare.glare_mask,
        )
        t3 = time.perf_counter()

        preprocess_ms = (t1 - t0) * 1000.0
        inference_ms = (t2 - t1) * 1000.0
        scoring_ms = (t3 - t2) * 1000.0
        total_ms = (t3 - t0) * 1000.0

        active_product = (
            requested_product.strip()
            if requested_product and requested_product.strip()
            else (state.calibration_info or {}).get("product_name", "default")
        )
        generation_id = state.memory_bank.metadata.generation_id
        bbox_dicts = [b.to_dict() for b in anomaly.bounding_boxes]

        row_id, timestamp = state.audit_db.record_inspection(
            product_name=active_product,
            generation_id=generation_id,
            verdict=anomaly.verdict,
            anomaly_score=anomaly.anomaly_score,
            severity=anomaly.severity,
            glare_percentage=anomaly.glare_percentage,
            glare_warning=anomaly.glare_warning,
            preprocess_ms=preprocess_ms,
            inference_ms=inference_ms,
            scoring_ms=scoring_ms,
            total_ms=total_ms,
            bounding_boxes=bbox_dicts,
        )

        orig_h, orig_w = prep.original_bgr.shape[:2]
        return {
            "id": row_id,
            "timestamp": timestamp,
            "product_name": active_product,
            "generation_id": generation_id,
            "verdict": anomaly.verdict,
            "anomaly_score": round(anomaly.anomaly_score, 6),
            "severity": anomaly.severity,
            "glare_percentage": round(anomaly.glare_percentage, 4),
            "glare_warning": anomaly.glare_warning,
            "excessive_glare": anomaly.excessive_glare,
            "latency_ms": {
                "preprocess": round(preprocess_ms, 2),
                "inference": round(inference_ms, 2),
                "scoring": round(scoring_ms, 2),
                "total": round(total_ms, 2),
            },
            "image_width": orig_w,
            "image_height": orig_h,
            "roi_coords": list(prep.roi_coords),
            "bounding_boxes": bbox_dicts,
            "heatmap_grid": anomaly.heatmap_grid,
            "heatmap_image": heatmap_uri,
            "processed_image": processed_uri,
            "thresholds": state.thresholds.to_dict(),
        }


def create_app(
    app_cfg: AppConfig = CONFIG,
    extractor: Optional[DINOv2FeatureExtractor] = None,
    audit_db: Optional[AuditDatabase] = None,
) -> FastAPI:
    """Create and configure the FastAPI application with injected or default state."""
    runtime_state = BackendRuntimeState(
        app_cfg=app_cfg,
        extractor=extractor,
        audit_db=audit_db,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        runtime_state.load_persisted_calibration()
        yield

    application = FastAPI(
        title="The Toy Factory Saboteur API",
        description="Real-time, zero-defect-label industrial visual inspection powered by frozen DINOv2-S.",
        version="1.0.0",
        lifespan=lifespan,
    )
    application.state.runtime = runtime_state

    # Restrict CORS to local development origins and file:// previewing.
    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$|^null$",
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    @application.get("/api/health", response_model=HealthResponse, tags=["System"])
    def get_health() -> HealthResponse:
        """Report backend status, DINOv2-S engine readiness, compute device, and calibration state."""
        ext = runtime_state.extractor
        return HealthResponse(
            status="online",
            engine=EngineStatusResponse(
                loaded=ext.is_loaded,
                model_name=ext.config.model_name,
                device=str(ext.device),
                input_size=ext.config.input_size,
                patch_size=ext.config.patch_size,
                feature_layers=list(ext.config.feature_layers),
                pretrained=ext.config.pretrained,
            ),
            calibration=runtime_state.get_calibration_status(),
        )

    @application.get("/api/stats", response_model=StatsResponse, tags=["Audit"])
    def get_stats() -> StatsResponse:
        """Return actual SQLite inspection counts (PASS/REJECT/OOD) and calibration metadata."""
        counts = runtime_state.audit_db.get_stats()
        return StatsResponse(
            total=counts["total"],
            **{
                "pass": counts["pass"],
                "reject": counts["reject"],
                "ood": counts["ood"],
            },
            calibration=runtime_state.get_calibration_status(),
        )

    @application.post("/api/calibrate", tags=["Inspection"])
    async def calibrate_product(
        product_name: str = Form(..., min_length=1, max_length=120),
        files: List[UploadFile] = File(...),
    ) -> Dict[str, Any]:
        """Enroll normal product frames, build a memory bank, calibrate holdout thresholds, and persist."""
        sku = product_name.strip()
        if not sku:
            raise HTTPException(status_code=422, detail="product_name cannot be blank.")
        if len(files) < 2 and runtime_state.cfg.scoring.calibration_holdout_ratio > 0.0:
            raise HTTPException(
                status_code=422,
                detail="At least 2 normal images are required for training + holdout calibration.",
            )

        decoded_frames: List[Tuple[str, np.ndarray]] = []
        for idx, upload in enumerate(files):
            raw = await upload.read()
            fname = upload.filename or f"normal_{idx}.png"
            decoded_frames.append((fname, _decode_upload_bytes(raw, fname)))

        try:
            return await run_in_threadpool(_calibrate_sync, runtime_state, sku, decoded_frames)
        except (ImageValidationError, InsufficientEnrollmentDataError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DINOv2EngineError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"AI engine unavailable: {exc}",
            ) from exc
        except (MemoryBankError, PostprocessError) as exc:
            raise HTTPException(status_code=500, detail=f"Calibration failed: {exc}") from exc

    @application.post("/api/inspect", tags=["Inspection"])
    async def inspect_frame(
        file: UploadFile = File(...),
        product_name: Optional[str] = Form(None),
    ) -> Dict[str, Any]:
        """Inspect an uploaded product image against the calibrated normal memory bank."""
        raw = await file.read()
        fname = file.filename or "frame.png"
        frame_arr = _decode_upload_bytes(raw, fname)

        try:
            return await run_in_threadpool(_inspect_sync, runtime_state, frame_arr, product_name)
        except HTTPException:
            raise
        except ImageValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except DINOv2EngineError as exc:
            raise HTTPException(
                status_code=503,
                detail=f"AI engine unavailable: {exc}",
            ) from exc
        except (MemoryBankError, PostprocessError) as exc:
            raise HTTPException(status_code=500, detail=f"Inspection scoring failed: {exc}") from exc

    @application.get("/api/history", tags=["Audit"])
    def get_history(
        verdict: Optional[str] = Query(None, description="Filter by PASS, REJECT, or OOD"),
        search: Optional[str] = Query(None, description="Search product, verdict, severity, or timestamp"),
        limit: int = Query(100, ge=1, le=1000),
        offset: int = Query(0, ge=0),
    ) -> Dict[str, Any]:
        """Fetch paginated inspection records from SQLite."""
        items, total = runtime_state.audit_db.list_inspections(
            verdict=verdict,
            search=search,
            limit=limit,
            offset=offset,
        )
        return {
            "items": items,
            "total": total,
            "limit": limit,
            "offset": offset,
        }

    @application.get("/api/history/export", tags=["Audit"])
    def export_history_csv(
        verdict: Optional[str] = Query(None, description="Optional PASS/REJECT/OOD filter"),
        search: Optional[str] = Query(None, description="Optional search term"),
    ) -> Response:
        """Export inspection audit history as downloadable CSV."""
        csv_text = runtime_state.audit_db.export_inspections_csv(verdict=verdict, search=search)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="toy_factory_saboteur_audit.csv"'
            },
        )

    @application.get("/api/benchmarks", tags=["System"])
    def get_benchmarks() -> Dict[str, Any]:
        """Return observed backend latency, throughput, and memory-bank footprint."""
        summary = runtime_state.audit_db.get_benchmark_summary()
        bank_mb: Optional[float] = None
        bank_vectors: Optional[int] = None
        if runtime_state.memory_bank is not None:
            stats = runtime_state.memory_bank.get_memory_stats()
            bank_mb = round(stats.total_megabytes, 4)
            bank_vectors = stats.total_vectors

        return {
            "device": str(runtime_state.extractor.device),
            "sample_count": summary["sample_count"],
            "avg_preprocess_latency_ms": summary["avg_preprocess_latency_ms"],
            "avg_inference_latency_ms": summary["avg_inference_latency_ms"],
            "avg_scoring_latency_ms": summary["avg_scoring_latency_ms"],
            "avg_total_latency_ms": summary["avg_total_latency_ms"],
            "throughput_fps": summary["throughput_fps"],
            "memory_bank_mb": bank_mb,
            "memory_bank_vectors": bank_vectors,
            "score_trend": summary["score_trend"],
        }

    @application.get("/api/architecture", tags=["System"])
    def get_architecture() -> Dict[str, Any]:
        """Return the active inspection pipeline stages and configuration parameters."""
        m = runtime_state.cfg.model
        p = runtime_state.cfg.preprocess
        s = runtime_state.cfg.scoring
        return {
            "pipeline": [
                {"step": 1, "name": "Image Input", "module": "preprocess.py"},
                {"step": 2, "name": "ROI Extraction", "module": "preprocess.py"},
                {"step": 3, "name": "LAB + CLAHE + Glare Detection", "module": "preprocess.py"},
                {"step": 4, "name": "DINOv2-S Feature Extraction", "module": "engine_dinov2.py"},
                {"step": 5, "name": "Normal Memory Bank", "module": "memory_bank.py"},
                {"step": 6, "name": "Anomaly Scoring", "module": "postprocess.py"},
                {"step": 7, "name": "Heatmap & Bounding Boxes", "module": "postprocess.py"},
                {"step": 8, "name": "PASS / REJECT / OOD Verdict", "module": "postprocess.py"},
            ],
            "config": {
                "model": {
                    "model_name": m.model_name,
                    "input_size": m.input_size,
                    "patch_size": m.patch_size,
                    "feature_layers": list(m.feature_layers),
                    "num_rotations": m.num_rotations,
                    "device": m.device,
                },
                "preprocess": {
                    "roi_center_scale": p.roi_center_scale,
                    "roi_box": list(p.roi_box),
                    "clahe_clip_limit": p.clahe_clip_limit,
                    "clahe_tile_grid_size": list(p.clahe_tile_grid_size),
                    "glare_l_threshold": p.glare_l_threshold,
                    "glare_area_warn_ratio": p.glare_area_warn_ratio,
                    "glare_area_reject_ratio": p.glare_area_reject_ratio,
                },
                "scoring": {
                    "calibration_holdout_ratio": s.calibration_holdout_ratio,
                    "max_memory_bank_vectors_per_layer": s.max_memory_bank_vectors_per_layer,
                    "max_vectors_per_frame": s.max_vectors_per_frame,
                    "top_k_patches": s.top_k_patches,
                    "heatmap_blur_sigma": s.heatmap_blur_sigma,
                    "min_defect_area_px": s.min_defect_area_px,
                    "pass_quantile": s.pass_quantile,
                    "reject_multiplier": s.reject_multiplier,
                    "ood_multiplier": s.ood_multiplier,
                },
            },
        }

    # Mount static frontend last so /api/* and /docs always take precedence.
    if app_cfg.frontend_dir.exists():
        application.mount(
            "/",
            StaticFiles(directory=app_cfg.frontend_dir, html=True),
            name="frontend",
        )

    return application


app = create_app()
