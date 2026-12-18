"""Pydantic v2 request/response models."""
from __future__ import annotations

from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

TRANSLATION_TARGET = Literal[
    "Baghdadi",
    "Southern",
    "Northern",
    "MSA",
    "Kurdish (Sorani)",
    "Kurdish (Kurmanji)",
    "English",
]

DEFAULT_TRANSLATION_TARGETS: List[str] = [
    "Baghdadi",
    "Southern",
    "Northern",
    "MSA",
    "Kurdish (Sorani)",
    "Kurdish (Kurmanji)",
    "English",
]

GAME_MOOD = Literal["listening", "thinking", "guessing", "celebrating", "surprised"]


class _Base(BaseModel):
    model_config = ConfigDict(protected_namespaces=())


# ------------------------------------------------------------------ existing contracts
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
    detected_language: Optional[str] = None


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
    detected_language: Optional[str] = None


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
    openrouter_configured: bool = False
    tts_backend: str = "browser"
    whisper_available: bool = False


class ApiErrorResponse(_Base):
    code: str
    detail: str
    configured: Optional[bool] = None


# ------------------------------------------------------------------ translation
class TranslateRequest(_Base):
    text: str = Field(..., min_length=1, max_length=3000)
    source_language: str = Field(default="auto", max_length=40)
    targets: List[TRANSLATION_TARGET] = Field(
        default_factory=lambda: list(DEFAULT_TRANSLATION_TARGETS),
        min_length=1,
        max_length=7,
    )
    mode: Literal["natural", "literal"] = "natural"


class TranslationVariant(_Base):
    text: str
    note: str = ""


class TranslateResponse(_Base):
    source_text: str
    detected_source: str
    mode: Literal["natural", "literal"]
    translations: Dict[str, TranslationVariant]
    overall_note: str = ""
    model_used: str
    inference_ms: int


# ------------------------------------------------------------------ chat tutor
class ChatHistoryMessage(_Base):
    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=2000)


class ChatRequest(_Base):
    message: str = Field(..., min_length=1, max_length=2000)
    history: List[ChatHistoryMessage] = Field(default_factory=list, max_length=20)
    target_language: TRANSLATION_TARGET = "English"
    reply_mode: Literal["auto", "iraqi_arabic", "kurdish_sorani", "kurdish_kurmanji", "english"] = "auto"
    include_dialect_analysis: bool = True
    dialect_model: Literal["marbert", "svm"] = "svm"


class ChatDialectAnalysis(_Base):
    detected_language: str
    predicted_dialect: str
    probabilities: Dict[str, float]
    is_uncertain: bool
    model_used: str
    mode: Literal["trained", "heuristic_demo"]


class ChatResponse(_Base):
    reply: str
    reply_language: str
    translation: str
    dialect_notes: str = ""
    dialect_analysis: Optional[ChatDialectAnalysis] = None
    model_used: str
    inference_ms: int


# ------------------------------------------------------------------ voice translate
class VoiceTranslateResponse(_Base):
    transcript: str
    detected_language: str
    predicted_dialect: str
    probabilities: Dict[str, float]
    is_uncertain: bool = False
    dialect_model_used: str
    dialect_mode: Literal["trained", "heuristic_demo"]
    translation: TranslateResponse
    timings_ms: Dict[str, int]
    note: Optional[str] = None


# ------------------------------------------------------------------ dialect guesser game
class GameStatePayload(_Base):
    turn_number: int = Field(default=0, ge=0, le=30)
    probabilities: Dict[str, float] = Field(default_factory=dict)
    eliminated: List[str] = Field(default_factory=list, max_length=10)
    clues: List[str] = Field(default_factory=list, max_length=20)


class GameTurnRequest(_Base):
    action: Literal["clue", "lock_guess", "reject_guess", "reset"] = "clue"
    text: Optional[str] = Field(default=None, max_length=1000)
    model_type: Literal["marbert", "svm"] = "svm"
    state: GameStatePayload = Field(default_factory=GameStatePayload)


class GameTurnResponse(_Base):
    turn_number: int
    mood: GAME_MOOD
    status: Literal["in_progress", "guessed", "exhausted", "reset"]
    candidate: Optional[str] = None
    probabilities: Dict[str, float]
    turn_probabilities: Dict[str, float] = Field(default_factory=dict)
    top_tokens: List[TokenAttribution] = Field(default_factory=list)
    eliminated: List[str] = Field(default_factory=list)
    clues: List[str] = Field(default_factory=list)
    detected_language: Optional[str] = None
    is_uncertain: bool = False
    can_lock_guess: bool = False
    character_line: str
    suggested_prompt: str
    classifier_model_used: str
    classifier_mode: Literal["trained", "heuristic_demo"]
    commentary_source: Literal["openrouter", "local_fallback"]
    commentary_note: Optional[str] = None
    inference_ms: int


# ------------------------------------------------------------------ optional TTS
class TTSRequest(_Base):
    text: str = Field(..., min_length=1, max_length=1200)
    language: str = Field(default="Baghdadi", max_length=40)
    voice: Optional[str] = Field(default=None, max_length=80)
