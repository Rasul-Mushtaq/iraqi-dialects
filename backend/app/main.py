"""FastAPI entrypoint.  Run from backend/:  uvicorn app.main:app --reload --port 8000"""
import logging
import os
import shutil

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .routers import audio_predict, text_predict
from .schemas import HealthResponse
from .services.audio_inference import audio_service
from .services.preprocessing import LABELS
from .services.text_inference import text_service

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Intra-Iraqi Dialect Identification API", version="1.0.0")

origins = [o.strip() for o in os.getenv(
    "ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",") if o.strip()]
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                   allow_methods=["*"], allow_headers=["*"])

app.include_router(text_predict.router)
app.include_router(audio_predict.router)


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    models = {
        "svm": text_service.is_trained("svm"),
        "marbert": text_service.is_trained("marbert"),
        "mfcc": audio_service.is_trained("mfcc"),
        "wav2vec2": audio_service.is_trained("wav2vec2"),
    }
    return HealthResponse(status="ok", labels=text_service.active_labels(), models=models,
                          mode="trained" if any(models.values()) else "heuristic_demo",
                          ffmpeg=shutil.which("ffmpeg") is not None)


@app.get("/")
def root():
    return {"name": app.title, "docs": "/docs", "health": "/api/health"}
