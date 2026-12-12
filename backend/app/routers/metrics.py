"""Offline evaluation metrics."""
import json

from fastapi import APIRouter, HTTPException

from app.config import METRICS_PATH

router = APIRouter(prefix="/api/v1", tags=["metrics"])


@router.get("/metrics")
def metrics() -> dict:
    """Precision@10, Recall@10, NDCG@10 and Coverage per model from the last training run."""
    if not METRICS_PATH.exists():
        raise HTTPException(404, "Metrics not available; run training first")
    return json.loads(METRICS_PATH.read_text())
