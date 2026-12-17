"""DINOv2-S feature extraction and memory bank engine.

Responsibilities (pending implementation):
- Load frozen vit_small_patch14_dinov2 with CUDA/CPU auto-fallback.
- Extract and fuse multi-layer patch embeddings from transformer blocks 8 and 11.
- Apply 8-orientation rotation augmentation for rotation-tolerant normal modeling.
- Build the normal-image feature memory bank from ~15s of normal frames.
- Compute patch-level cosine similarity anomaly maps and calibrate thresholds
  using held-out normal samples.
"""
