"""FastAPI application: CORS, routers, lifespan model loader and static frontend."""
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import FRONTEND_DIR
from app.routers import events, metrics, recommendations, users
from ml.train_and_evaluate import load_recommender


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load (or train) models once at startup."""
    app.state.rec = load_recommender()
    yield


app = FastAPI(title="Hybrid E-Commerce Recommender", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
for r in (users.router, recommendations.router, events.router, metrics.router):
    app.include_router(r)


@app.get("/api/v1/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok"}


app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
