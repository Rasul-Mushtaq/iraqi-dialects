import logging
import os

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from ..schemas import AudioPredictResponse
from ..services.audio_inference import audio_service
from ..services.preprocessing import AudioDecodeError

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/predict", tags=["predict"])
MAX_BYTES = int(os.getenv("MAX_AUDIO_MB", "15")) * 1024 * 1024


@router.post("/audio", response_model=AudioPredictResponse)
def predict_audio(
    file: UploadFile = File(...),
    model_type: str = Form("wav2vec2"),
    transcribe: bool = Form(True),
) -> AudioPredictResponse:
    if model_type not in ("wav2vec2", "mfcc"):
        raise HTTPException(status_code=422, detail="model_type must be 'wav2vec2' or 'mfcc'.")
    data = file.file.read(MAX_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_BYTES:
        raise HTTPException(status_code=413, detail=f"Audio larger than {MAX_BYTES // 1048576} MB.")
    try:
        result = audio_service.predict(data, file.filename or "", model_type, transcribe)
    except AudioDecodeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        logger.exception("Audio inference failed")
        raise HTTPException(status_code=500, detail=f"Audio inference failed: {exc}") from exc
    return AudioPredictResponse(**result)
