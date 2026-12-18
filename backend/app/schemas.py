"""Pydantic request/response models."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class _Base(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


class TextPredictRequest(_Base):
    text: str = Field(..., min_length=1, max_length=5000)
    model_type: Literal["marbert", "svm"] = "marbert"


class TextBatchPredictRequest(_Base):
    texts: List[str] = Field(..., min_length=1, max_length=50)
    model_type: Literal["marbert", "svm"] = "marbert"


class TokenAttribution(_Base):
    token: str
    weight: float


class _Prediction(_Base):
    predicted_dialect: str
    probabilities: Dict[str, float]
    is_uncertain: bool = False
    uncertainty_reason: Optional[Literal["low_confidence", "close_regions"]] = None
    model_used: str
    mode: Literal["trained", "heuristic_demo"]
    inference_ms: int
    note: Optional[str] = None


class TextPredictResponse(_Prediction):
    token_attributions: List[TokenAttribution]


class TextBatchItem(_Base):
    index: int
    text: str
    predicted_dialect: Optional[str] = None
    probabilities: Dict[str, float] = Field(default_factory=dict)
    is_uncertain: bool = False
    uncertainty_reason: Optional[Literal["low_confidence", "close_regions"]] = None
    model_used: str
    mode: Literal["trained", "heuristic_demo"]
    inference_ms: int = 0
    note: Optional[str] = None
    error: Optional[str] = None


class TextBatchPredictResponse(_Base):
    results: List[TextBatchItem]
    total: int
    uncertain_count: int
    model_used: str
    mode: Literal["trained", "heuristic_demo"]
    total_inference_ms: int


class AudioPredictResponse(_Prediction):
    duration_sec: float
    num_chunks: int
    waveform_peaks: List[float]
    transcript: Optional[str] = None


class HealthResponse(_Base):
    status: str
    labels: List[str]
    models: Dict[str, bool]
    mode: Literal["trained", "heuristic_demo"]
    ffmpeg: bool
