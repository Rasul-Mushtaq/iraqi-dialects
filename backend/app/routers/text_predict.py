import logging

from fastapi import APIRouter, HTTPException

from ..schemas import TextBatchPredictRequest, TextBatchPredictResponse, TextPredictRequest, TextPredictResponse
from ..services.preprocessing import normalize_text
from ..services.text_inference import text_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/predict", tags=["predict"])


@router.post("/text", response_model=TextPredictResponse)
def predict_text(req: TextPredictRequest) -> TextPredictResponse:
    # sync endpoint: FastAPI runs it in a worker thread, so model inference never blocks the event loop
    if not normalize_text(req.text):
        raise HTTPException(status_code=422, detail="Text is empty after normalisation.")
    try:
        return TextPredictResponse(**text_service.predict(req.text, req.model_type))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Text inference failed")
        raise HTTPException(status_code=500, detail=f"Text inference failed: {exc}") from exc


@router.post("/batch", response_model=TextBatchPredictResponse)
def predict_batch(req: TextBatchPredictRequest) -> TextBatchPredictResponse:
    try:
        return TextBatchPredictResponse(**text_service.predict_batch(req.texts, req.model_type))
    except Exception as exc:  # noqa: BLE001
        logger.exception("Batch text inference failed")
        raise HTTPException(status_code=500, detail=f"Batch text inference failed: {exc}") from exc
