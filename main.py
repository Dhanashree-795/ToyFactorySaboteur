"""FastAPI backend entrypoint.

Responsibilities (pending implementation):
- Initialize configuration, DINOv2-S engine, and SQLite audit database.
- Expose REST/WebSocket endpoints for normal enrollment (~15s stream/batch),
  threshold calibration, live frame inspection, and audit log queries.
- Serve static frontend assets from frontend/ while keeping AI logic decoupled.
"""
