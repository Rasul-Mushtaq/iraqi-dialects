"""Language Hub routes: translation, voice-translate, translating chat tutor, dialect guesser game, optional TTS."""
from __future__ import annotations

import json
import logging
import math
import os
import time
from typing import Dict, List, Optional

from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile
from fastapi.responses import JSONResponse

from ..schemas import (
    DEFAULT_TRANSLATION_TARGETS,
    ChatDialectAnalysis,
    ChatRequest,
    ChatResponse,
    GameTurnRequest,
    GameTurnResponse,
    TranslateRequest,
    TranslateResponse,
    TranslationVariant,
    TTSRequest,
    VoiceTranslateResponse,
)
from ..services import openrouter, tts
from ..services.audio_inference import audio_service
from ..services.lang_detect import detect_language
from ..services.preprocessing import TARGET_SR, AudioDecodeError, load_audio_bytes, normalize_text
from ..services.text_inference import text_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api", tags=["language"])
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_MB", "15")) * 1024 * 1024


def _openrouter_error_response(exc: openrouter.OpenRouterError) -> JSONResponse:
    content = {"code": exc.code, "detail": str(exc)}
    if exc.code == "missing_openrouter_key":
        content["configured"] = False
    return JSONResponse(status_code=exc.status_code, content=content)


def _normalize_targets(raw: Optional[str]) -> List[str]:
    if not raw or not raw.strip():
        return list(DEFAULT_TRANSLATION_TARGETS)
    allowed = set(DEFAULT_TRANSLATION_TARGETS)
    parsed: List[str] = []
    txt = raw.strip()
    if txt.startswith("["):
        try:
            arr = json.loads(txt)
            if isinstance(arr, list):
                parsed = [str(x).strip() for x in arr if str(x).strip() in allowed]
        except ValueError:
            parsed = []
    if not parsed:
        parsed = [p.strip() for p in txt.split(",") if p.strip() in allowed]
    return parsed or list(DEFAULT_TRANSLATION_TARGETS)


def _build_translate_response(
    source_text: str,
    targets: List[str],
    mode: str,
    parsed: dict,
    model_used: str,
    elapsed_ms: int,
) -> TranslateResponse:
    raw_map = parsed.get("translations") if isinstance(parsed.get("translations"), dict) else {}
    out_map: Dict[str, TranslationVariant] = {}
    for target in targets:
        item = raw_map.get(target)
        if isinstance(item, dict):
            out_map[target] = TranslationVariant(
                text=str(item.get("text") or "").strip(),
                note=str(item.get("note") or "").strip(),
            )
        elif isinstance(item, str):
            out_map[target] = TranslationVariant(text=item.strip(), note="")
        else:
            out_map[target] = TranslationVariant(text="", note="No translation returned for this variety.")
    detected = str(parsed.get("detected_source") or detect_language(source_text)[0]).strip()
    overall = str(parsed.get("overall_note") or "").strip()
    return TranslateResponse(
        source_text=source_text,
        detected_source=detected,
        mode=mode,  # type: ignore[arg-type]
        translations=out_map,
        overall_note=overall,
        model_used=model_used,
        inference_ms=elapsed_ms,
    )


def _pool_probabilities(
    prev: Dict[str, float],
    latest: Dict[str, float],
    active_labels: List[str],
    eliminated: List[str],
) -> Dict[str, float]:
    """Combine prior turn probabilities with latest evidence in log space, excluding eliminated labels."""
    elim_set = set(eliminated)
    candidates = [l for l in active_labels if l not in elim_set]
    if not candidates:
        return {l: 0.0 for l in active_labels}
    eps = 1e-4
    scores: Dict[str, float] = {}
    has_prev = bool(prev) and any(prev.get(c, 0.0) > 0 for c in candidates)
    for lab in candidates:
        lp_new = math.log(max(eps, float(latest.get(lab, eps))))
        if has_prev:
            lp_prev = math.log(max(eps, float(prev.get(lab, eps))))
            scores[lab] = lp_prev + 0.85 * lp_new
        else:
            scores[lab] = lp_new
    max_s = max(scores.values())
    exps = {k: math.exp(v - max_s) for k, v in scores.items()}
    total = sum(exps.values()) or 1.0
    return {
        lab: round((exps[lab] / total) if lab in exps else 0.0, 4)
        for lab in active_labels
    }


def _local_game_line(
    mood: str,
    candidate: Optional[str],
    top_tokens: List[dict],
    eliminated: List[str],
    mode: str,
) -> tuple[str, str]:
    cue = top_tokens[0]["token"] if top_tokens else ""
    demo_tag = " (using marker heuristic demo)" if mode == "heuristic_demo" else ""
    if mood == "reset":
        return (
            "Fresh round. Give me a natural sentence from your city and I will narrow it down.",
            "Try saying how you ask 'what?' or what you are doing right now.",
        )
    if mood == "celebrating":
        return (
            f"Locked in on {candidate}{demo_tag}. That phrasing pointed steadily in one direction.",
            "Start a new round anytime to test another speaker or region.",
        )
    if mood == "surprised":
        if not candidate:
            return (
                "You eliminated every active region in the current model. Reset the round to try again.",
                "Add a verified 4th region dataset to expand the roster beyond these classes.",
            )
        return (
            f"Fair catch. Dropping {eliminated[-1] if eliminated else 'that guess'} and pivoting to {candidate}{demo_tag}.",
            "Give me one more everyday phrase, like inviting a friend over or describing yesterday.",
        )
    if mood == "guessing":
        hint = f" '{cue}' stood out." if cue else ""
        return (
            f"My strongest lead is {candidate}{hint} Lock it in if I am right, or drop another clue{demo_tag}.",
            "Use a verb or greeting you would say to family at home.",
        )
    hint = f" I noticed '{cue}', though the regions are still close." if cue else ""
    return (
        f"Interesting clue.{hint} Right now {candidate or 'no single region'} is slightly ahead{demo_tag}.",
        "Try another short sentence with a question word or time expression.",
    )


# ------------------------------------------------------------------ routes
@router.post("/translate", response_model=TranslateResponse)
def translate(req: TranslateRequest):
    t0 = time.perf_counter()
    clean = req.text.strip()
    if not clean:
        raise HTTPException(status_code=422, detail="Text must not be blank.")
    targets = list(dict.fromkeys(req.targets))
    try:
        parsed, model_used = openrouter.translate_text(
            text=clean,
            targets=targets,
            source_language=req.source_language,
            mode=req.mode,
        )
    except openrouter.OpenRouterError as exc:
        return _openrouter_error_response(exc)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return _build_translate_response(clean, targets, req.mode, parsed, model_used, elapsed_ms)


@router.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    t0 = time.perf_counter()
    msg = req.message.strip()
    if not msg:
        raise HTTPException(status_code=422, detail="Message must not be blank.")

    dialect_analysis: Optional[ChatDialectAnalysis] = None
    dialect_ctx: Optional[dict] = None
    if req.include_dialect_analysis and normalize_text(msg):
        res = text_service.predict(msg, model_type=req.dialect_model)
        det = res.get("detected_language") or detect_language(msg)[0]
        dialect_analysis = ChatDialectAnalysis(
            detected_language=det,
            predicted_dialect=res["predicted_dialect"],
            probabilities=res["probabilities"],
            is_uncertain=res["is_uncertain"],
            model_used=res["model_used"],
            mode=res["mode"],
        )
        dialect_ctx = dialect_analysis.model_dump()

    history_dicts = [{"role": h.role, "content": h.content} for h in req.history[-12:]]
    try:
        parsed, model_used = openrouter.chat_turn(
            message=msg,
            history=history_dicts,
            target_language=req.target_language,
            reply_mode=req.reply_mode,
            dialect_context=dialect_ctx,
        )
    except openrouter.OpenRouterError as exc:
        return _openrouter_error_response(exc)

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return ChatResponse(
        reply=str(parsed.get("reply") or "").strip(),
        reply_language=str(parsed.get("reply_language") or "english").strip(),
        translation=str(parsed.get("translation") or "").strip(),
        dialect_notes=str(parsed.get("dialect_notes") or "").strip(),
        dialect_analysis=dialect_analysis,
        model_used=model_used,
        inference_ms=elapsed_ms,
    )


@router.post("/voice-translate", response_model=VoiceTranslateResponse)
def voice_translate(
    file: UploadFile = File(...),
    target_languages: str = Form(""),
    source_language: str = Form("auto"),
    mode: str = Form("natural"),
    dialect_model: str = Form("svm"),
):
    if mode not in ("natural", "literal"):
        raise HTTPException(status_code=422, detail="mode must be 'natural' or 'literal'.")
    if dialect_model not in ("svm", "marbert"):
        raise HTTPException(status_code=422, detail="dialect_model must be 'svm' or 'marbert'.")
    if not openrouter.is_configured():
        return _openrouter_error_response(openrouter.OpenRouterConfigError())

    data = file.file.read(MAX_AUDIO_BYTES + 1)
    if not data:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail=f"Audio larger than {MAX_AUDIO_BYTES // 1048576} MB.")

    t_total = time.perf_counter()
    try:
        t0 = time.perf_counter()
        y = load_audio_bytes(data, file.filename or "")
        decode_ms = int((time.perf_counter() - t0) * 1000)
    except AudioDecodeError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc

    if y.size / TARGET_SR < 0.3:
        raise HTTPException(status_code=422, detail="Audio is shorter than 0.3 seconds.")

    t0 = time.perf_counter()
    lang_hint = "auto" if source_language == "auto" else source_language
    transcript, asr_meta = audio_service.transcribe_with_meta(y, language_hint=lang_hint)
    stt_ms = int((time.perf_counter() - t0) * 1000)
    if not transcript:
        reason = asr_meta.get("error") or "No speech detected in audio."
        return JSONResponse(
            status_code=503 if asr_meta.get("error") else 422,
            content={"code": "stt_unavailable", "detail": f"Could not transcribe audio: {reason}"},
        )

    t0 = time.perf_counter()
    det_lang, _ = detect_language(transcript)
    dialect_res = text_service.predict(transcript, model_type=dialect_model)
    detect_ms = int((time.perf_counter() - t0) * 1000)

    targets = _normalize_targets(target_languages)
    t0 = time.perf_counter()
    try:
        parsed, tr_model = openrouter.translate_text(
            text=transcript,
            targets=targets,
            source_language=source_language if source_language != "auto" else det_lang,
            mode=mode,  # type: ignore[arg-type]
        )
    except openrouter.OpenRouterError as exc:
        return _openrouter_error_response(exc)
    translate_ms = int((time.perf_counter() - t0) * 1000)
    total_ms = int((time.perf_counter() - t_total) * 1000)

    translation = _build_translate_response(transcript, targets, mode, parsed, tr_model, translate_ms)
    note = dialect_res.get("note")
    if asr_meta.get("backend"):
        stt_note = f"Transcribed via {asr_meta['backend']}."
        note = f"{stt_note} {note}" if note else stt_note

    return VoiceTranslateResponse(
        transcript=transcript,
        detected_language=det_lang,
        predicted_dialect=dialect_res["predicted_dialect"],
        probabilities=dialect_res["probabilities"],
        is_uncertain=dialect_res["is_uncertain"],
        dialect_model_used=dialect_res["model_used"],
        dialect_mode=dialect_res["mode"],
        translation=translation,
        timings_ms={
            "decode": decode_ms,
            "stt": stt_ms,
            "detect": detect_ms,
            "translate": translate_ms,
            "total": total_ms,
        },
        note=note,
    )


@router.post("/game/turn", response_model=GameTurnResponse)
def game_turn(req: GameTurnRequest):
    t0 = time.perf_counter()
    active_labels = text_service.active_labels()
    uniform = {l: round(1.0 / max(1, len(active_labels)), 4) for l in active_labels}

    if req.action == "reset":
        used, mode = text_service._resolve_active_model(req.model_type)  # noqa: SLF001
        line, prompt = _local_game_line("reset", None, [], [], mode)
        return GameTurnResponse(
            turn_number=0,
            mood="listening",
            status="reset",
            candidate=None,
            probabilities=uniform,
            turn_probabilities={},
            top_tokens=[],
            eliminated=[],
            clues=[],
            detected_language=None,
            is_uncertain=False,
            can_lock_guess=False,
            character_line=line,
            suggested_prompt=prompt,
            classifier_model_used=used,
            classifier_mode=mode,  # type: ignore[arg-type]
            commentary_source="local_fallback",
            commentary_note=None,
            inference_ms=int((time.perf_counter() - t0) * 1000),
        )

    eliminated = list(dict.fromkeys(e for e in req.state.eliminated if e in active_labels))
    clues = list(req.state.clues)
    turn_probs: Dict[str, float] = {}
    top_tokens: List[dict] = []
    det_lang: Optional[str] = None
    used, mode = text_service._resolve_active_model(req.model_type)  # noqa: SLF001
    is_uncertain = False

    if req.action == "lock_guess":
        remaining = {l: float(req.state.probabilities.get(l, 0.0)) for l in active_labels if l not in eliminated}
        candidate = max(remaining, key=remaining.get) if remaining else None
        mood = "celebrating"
        status = "guessed"
        pooled = dict(req.state.probabilities) if req.state.probabilities else uniform
        turn_num = req.state.turn_number
    elif req.action == "reject_guess":
        remaining = {l: float(req.state.probabilities.get(l, 0.0)) for l in active_labels if l not in eliminated}
        if remaining:
            wrong = max(remaining, key=remaining.get)
            eliminated.append(wrong)
        still_left = [l for l in active_labels if l not in eliminated]
        if not still_left:
            pooled = {l: 0.0 for l in active_labels}
            candidate = None
            mood = "surprised"
            status = "exhausted"
        else:
            raw_rem = {l: max(1e-4, float(req.state.probabilities.get(l, 0.0))) for l in still_left}
            total = sum(raw_rem.values()) or 1.0
            pooled = {l: round((raw_rem[l] / total) if l in raw_rem else 0.0, 4) for l in active_labels}
            candidate = max(still_left, key=lambda l: pooled[l])
            mood = "surprised"
            status = "in_progress"
        turn_num = req.state.turn_number
    else:
        raw_text = (req.text or "").strip()
        if not raw_text or not normalize_text(raw_text):
            raise HTTPException(status_code=422, detail="Provide a non-empty clue sentence.")
        pred = text_service.predict(raw_text, model_type=req.model_type)
        used = pred["model_used"]
        mode = pred["mode"]
        det_lang = pred.get("detected_language")
        turn_probs = pred["probabilities"]
        is_uncertain = pred["is_uncertain"]
        clues = (clues + [raw_text])[-10:]
        pooled = _pool_probabilities(req.state.probabilities, turn_probs, active_labels, eliminated)
        remaining = {l: pooled[l] for l in active_labels if l not in eliminated}
        candidate = max(remaining, key=remaining.get) if remaining else None
        top_tokens = sorted(pred.get("token_attributions") or [], key=lambda x: -x["weight"])[:6]
        turn_num = req.state.turn_number + 1
        top_p = pooled.get(candidate, 0.0) if candidate else 0.0
        mood = "guessing" if (candidate and (top_p >= 0.58 or turn_num >= 3)) else "thinking"
        status = "in_progress"

    remaining_count = len([l for l in active_labels if l not in eliminated])
    top_p = pooled.get(candidate, 0.0) if candidate else 0.0
    can_lock = bool(candidate and status == "in_progress" and (top_p >= 0.52 or remaining_count == 1 or turn_num >= 2))

    commentary_source = "local_fallback"
    commentary_note: Optional[str] = None
    char_line, suggested_prompt = _local_game_line(mood, candidate, top_tokens, eliminated, mode)

    if openrouter.is_configured() and status != "exhausted":
        try:
            parsed, _ = openrouter.game_commentary(
                turn_number=turn_num,
                action=req.action,
                latest_text=(req.text or "").strip(),
                cumulative_probs=pooled,
                top_tokens=top_tokens,
                candidate=candidate or "undecided",
                eliminated=eliminated,
                model_mode=mode,
            )
            cl = str(parsed.get("character_line") or "").strip()
            sp = str(parsed.get("suggested_prompt") or "").strip()
            if cl:
                char_line = cl
                suggested_prompt = sp or suggested_prompt
                commentary_source = "openrouter"
        except openrouter.OpenRouterError as exc:
            commentary_note = f"Using local commentary ({exc.code})."
    elif not openrouter.is_configured():
        commentary_note = "Set OPENROUTER_API_KEY in backend/.env for AI character commentary; playing with local commentary."

    return GameTurnResponse(
        turn_number=turn_num,
        mood=mood,  # type: ignore[arg-type]
        status=status,  # type: ignore[arg-type]
        candidate=candidate,
        probabilities=pooled,
        turn_probabilities=turn_probs,
        top_tokens=top_tokens,
        eliminated=eliminated,
        clues=clues,
        detected_language=det_lang,
        is_uncertain=is_uncertain,
        can_lock_guess=can_lock,
        character_line=char_line,
        suggested_prompt=suggested_prompt,
        classifier_model_used=used,
        classifier_mode=mode,  # type: ignore[arg-type]
        commentary_source=commentary_source,  # type: ignore[arg-type]
        commentary_note=commentary_note,
        inference_ms=int((time.perf_counter() - t0) * 1000),
    )


@router.post("/tts")
async def synthesize_tts(req: TTSRequest):
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=422, detail="Text must not be blank.")
    try:
        audio = await tts.synthesize_mp3(text=text, language=req.language, voice_override=req.voice)
    except tts.TTSUnavailableError as exc:
        return JSONResponse(status_code=503, content={"code": exc.code, "detail": str(exc)})
    return Response(content=audio, media_type="audio/mpeg", headers={"Cache-Control": "no-store"})
