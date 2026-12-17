"""Centralized configuration for The Toy Factory Saboteur inspection system."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Tuple


BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ModelConfig:
    """DINOv2-S backbone and feature extraction settings."""

    model_name: str = "vit_small_patch14_dinov2"
    pretrained: bool = True
    input_size: int = 336
    patch_size: int = 14
    feature_layers: Tuple[int, ...] = (8, 11)
    num_rotations: int = 8
    imagenet_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    imagenet_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)
    device: str = "auto"  # "auto" selects CUDA if available, otherwise CPU


@dataclass(frozen=True)
class PreprocessConfig:
    """ROI cropping, illumination normalization, and glare detection settings."""

    # Center ROI scale (0.1 to 1.0) used when roi_box is left at the full-frame default.
    roi_center_scale: float = 0.90
    # Explicit normalized ROI box (x1, y1, x2, y2); overrides roi_center_scale when != (0, 0, 1, 1).
    roi_box: Tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: Tuple[int, int] = (8, 8)
    glare_l_threshold: int = 245  # LAB L-channel threshold (0-255) for specular highlights
    glare_area_warn_ratio: float = 0.05
    glare_area_reject_ratio: float = 0.15


@dataclass(frozen=True)
class ScoringConfig:
    """Memory bank, calibration, heatmap, bounding box, and verdict settings."""

    calibration_holdout_ratio: float = 0.2
    max_memory_bank_vectors_per_layer: int = 20000
    max_vectors_per_frame: int = 256
    memory_bank_random_seed: int = 42
    top_k_patches: int = 5
    heatmap_blur_sigma: float = 4.0
    min_defect_area_px: int = 150
    pass_quantile: float = 0.95
    reject_multiplier: float = 1.35
    ood_multiplier: float = 2.25


@dataclass(frozen=True)
class AppConfig:
    """Storage, API, and runtime paths."""

    db_path: Path = BASE_DIR / "data" / "audit.db"
    memory_bank_dir: Path = BASE_DIR / "data" / "memory_banks"
    frontend_dir: Path = BASE_DIR / "frontend"
    model: ModelConfig = field(default_factory=ModelConfig)
    preprocess: PreprocessConfig = field(default_factory=PreprocessConfig)
    scoring: ScoringConfig = field(default_factory=ScoringConfig)


CONFIG = AppConfig()
