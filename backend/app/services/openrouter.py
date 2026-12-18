"""OpenRouter API client for translation, conversational tutoring, and dialect-guesser commentary.

All credentials are read strictly from environment variables on the server and never returned in
API responses or logged. When OPENROUTER_API_KEY is absent, callers receive OpenRouterConfigError
which routers translate into HTTP 503 with code="missing_openrouter_key".
"""
from __future__ import annotations

import json
import logging
import os
import re
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_MODEL = "openai/gpt-4o-mini"
REQUEST_TIMEOUT_SEC = float(os.getenv("OPENROUTER_TIMEOUT_SEC", "45"))

Purpose = Literal["chat", "translate", "game"]

TARGET_LANGUAGE_NAMES: Dict[str, str] = {
    "Baghdadi": "Iraqi Arabic (Baghdadi / Central gelet)",
    "Southern": "Iraqi Arabic (Southern: Basra, Nasiriyah, Amarah)",
    "Northern": "Iraqi Arabic (Northern: Moslawi / qeltu)",
    "MSA": "Modern Standard Arabic (الفصحى)",
    "Kurdish (Sorani)": "Central Kurdish / Sorani (Arabic script)",
    "Kurdish (Kurmanji)": "Northern Kurdish / Kurmanji (Latin Hawar script)",
    "English": "English",
}


class OpenRouterError(RuntimeError):
    """Base error for OpenRouter operations."""

    def __init__(self, message: str, status_code: int = 502, code: str = "openrouter_error") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class OpenRouterConfigError(OpenRouterError):
    """Raised when OPENROUTER_API_KEY is not configured."""

    def __init__(self) -> None:
        super().__init__(
            "OpenRouter is not configured. Set OPENROUTER_API_KEY in backend/.env and restart the backend.",
            status_code=503,
            code="missing_openrouter_key",
        )


def _api_key() -> str:
    return (os.getenv("OPENROUTER_API_KEY") or "").strip()


def _base_url() -> str:
    return (os.getenv("OPENROUTER_BASE_URL") or DEFAULT_BASE_URL).strip().rstrip("/")


def is_configured() -> bool:
    return bool(_api_key())


def get_model(purpose: Purpose = "chat") -> str:
    env_map = {
        "chat": "OPENROUTER_CHAT_MODEL",
        "translate": "OPENROUTER_TRANSLATE_MODEL",
        "game": "OPENROUTER_GAME_MODEL",
    }
    val = (os.getenv(env_map[purpose]) or "").strip()
    if val:
        return val
    fallback = (os.getenv("OPENROUTER_CHAT_MODEL") or "").strip()
    return fallback or DEFAULT_MODEL


def _sanitize(text: str) -> str:
    key = _api_key()
    if key and key in text:
        text = text.replace(key, "[REDACTED]")
    return re.sub(r"sk-or-[A-Za-z0-9_-]+", "[REDACTED]", text)


def _headers() -> Dict[str, str]:
    key = _api_key()
    if not key:
        raise OpenRouterConfigError()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
    }
    site_url = (os.getenv("OPENROUTER_SITE_URL") or "").strip()
    app_name = (os.getenv("OPENROUTER_APP_NAME") or "Iraqi Language & Dialect Hub").strip()
    if site_url:
        headers["HTTP-Referer"] = site_url
    if app_name:
        headers["X-Title"] = app_name
    return headers


def _extract_json(raw: str) -> Dict[str, Any]:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            data = json.loads(cleaned[start:end + 1])
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass
    raise OpenRouterError("OpenRouter returned malformed JSON.", status_code=502, code="invalid_model_output")


def chat_completion(
    messages: Sequence[Dict[str, str]],
    purpose: Purpose = "chat",
    temperature: float = 0.3,
    max_tokens: int = 900,
    response_format_json: bool = True,
) -> Tuple[str, str]:
    """Send a chat completion request to OpenRouter and return (content_text, model_used)."""
    if not is_configured():
        raise OpenRouterConfigError()
    model = get_model(purpose)
    url = f"{_base_url()}/chat/completions"
    payload: Dict[str, Any] = {
        "model": model,
        "messages": list(messages),
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if response_format_json:
        payload["response_format"] = {"type": "json_object"}

    try:
        resp = requests.post(url, headers=_headers(), json=payload, timeout=REQUEST_TIMEOUT_SEC)
    except requests.Timeout as exc:
        raise OpenRouterError("OpenRouter request timed out.", status_code=504, code="openrouter_timeout") from exc
    except requests.RequestException as exc:
        logger.warning("OpenRouter network error: %s", _sanitize(str(exc)))
        raise OpenRouterError("Could not reach OpenRouter API.", status_code=502, code="openrouter_unreachable") from exc

    # Some free/router models reject response_format={"type":"json_object"}; retry once without it.
    if resp.status_code == 400 and response_format_json and "response_format" in resp.text.lower():
        payload.pop("response_format", None)
        try:
            resp = requests.post(url, headers=_headers(), json=payload, timeout=REQUEST_TIMEOUT_SEC)
        except requests.RequestException as exc:
            raise OpenRouterError("Could not reach OpenRouter API.", status_code=502, code="openrouter_unreachable") from exc

    if resp.status_code == 401 or resp.status_code == 403:
        logger.warning("OpenRouter auth error (%s)", resp.status_code)
        raise OpenRouterError(
            "OpenRouter rejected the API key. Check OPENROUTER_API_KEY in backend/.env.",
            status_code=502,
            code="openrouter_auth_failed",
        )
    if resp.status_code == 429:
        raise OpenRouterError("OpenRouter rate limit reached. Try again shortly.", status_code=429, code="openrouter_rate_limit")
    if resp.status_code >= 400:
        detail = _sanitize(resp.text[:240])
        logger.warning("OpenRouter HTTP %s: %s", resp.status_code, detail)
        raise OpenRouterError(f"OpenRouter returned HTTP {resp.status_code}.", status_code=502, code="openrouter_http_error")

    try:
        body = resp.json()
        content = body["choices"][0]["message"]["content"]
        used_model = body.get("model") or model
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise OpenRouterError("Unexpected OpenRouter response structure.", status_code=502, code="invalid_model_output") from exc

    if not isinstance(content, str) or not content.strip():
        raise OpenRouterError("OpenRouter returned an empty response.", status_code=502, code="empty_model_output")
    return content.strip(), str(used_model)


def chat_json(
    messages: Sequence[Dict[str, str]],
    purpose: Purpose = "chat",
    temperature: float = 0.3,
    max_tokens: int = 900,
) -> Tuple[Dict[str, Any], str]:
    raw, model = chat_completion(
        messages=messages,
        purpose=purpose,
        temperature=temperature,
        max_tokens=max_tokens,
        response_format_json=True,
    )
    return _extract_json(raw), model


def translate_text(
    text: str,
    targets: Sequence[str],
    source_language: Optional[str] = None,
    mode: Literal["natural", "literal"] = "natural",
) -> Tuple[Dict[str, Any], str]:
    """Translate text side-by-side into requested Iraqi dialects, MSA, Kurdish varieties, and English."""
    target_desc = "\n".join(f'- "{t}": {TARGET_LANGUAGE_NAMES.get(t, t)}' for t in targets)
    style_rule = (
        "Prefer idiomatic, everyday spoken phrasing appropriate to each variety."
        if mode == "natural"
        else "Keep translations closer to the source word order and literal lexical meaning while staying grammatical."
    )
    system = (
        "You are an expert Iraqi linguist fluent in Baghdadi (Central gelet), Southern Iraqi (Basra/Nasiriyah/Amarah), "
        "Northern Iraqi (Moslawi/qeltu), Modern Standard Arabic, Central Kurdish (Sorani, Arabic script), "
        "Northern Kurdish (Kurmanji, Latin Hawar script), and English.\n"
        "Rules:\n"
        "1. Preserve Iraqi Arabic letters (چ گ پ ڤ) where natural in Baghdadi and Southern speech.\n"
        "2. For Northern (Moslawi), use authentic qeltu morphology (e.g., قلتو/رحتو, retained ق, ايش) only when natural.\n"
        "3. For Kurdish (Sorani), use proper Sorani Arabic script (ێ ۆ ڕ ڵ ە). For Kurdish (Kurmanji), use Latin Hawar script (ê î û ş ç).\n"
        f"4. {style_rule}\n"
        "5. Respond ONLY with a valid JSON object matching this exact schema:\n"
        '{\n'
        '  "detected_source": "<short name, e.g. Baghdadi Iraqi Arabic, Kurdish (Sorani), Kurdish (Kurmanji), English>",\n'
        '  "translations": {\n'
        '    "<exact target key>": {"text": "<translation>", "note": "<brief dialect/register note, 1 sentence or empty>"}\n'
        '  },\n'
        '  "overall_note": "<concise linguistic/register comparison across outputs, 1-2 sentences>"\n'
        '}'
    )
    src_line = f"Source language hint: {source_language}\n" if source_language and source_language != "auto" else ""
    user = f"{src_line}Mode: {mode}\nTargets:\n{target_desc}\n\nSource text:\n{text}"
    return chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        purpose="translate",
        temperature=0.25,
        max_tokens=1200,
    )


def chat_turn(
    message: str,
    history: Sequence[Dict[str, str]],
    target_language: str = "English",
    reply_mode: str = "auto",
    dialect_context: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], str]:
    """Run one turn of the translating Iraqi Arabic / Kurdish / English tutor chatbot."""
    dialect_line = ""
    if dialect_context:
        dialect_line = (
            f"\nLocal classifier reading on the user's latest message: "
            f"language={dialect_context.get('detected_language')}, "
            f"predicted_dialect={dialect_context.get('predicted_dialect')} "
            f"(mode={dialect_context.get('mode')}, probs={dialect_context.get('probabilities')}). "
            "If mode is heuristic_demo or input is non-Arabic, be honest about it."
        )
    system = (
        "You are a knowledgeable, respectful tutor for the Iraqi Language & Dialect Hub supporting "
        "Iraqi Arabic (Baghdadi, Southern, Northern/Moslawi), Kurdish (Sorani & Kurmanji), and English.\n"
        "Respond concisely and helpfully without filler, hype, or emojis.\n"
        f"Preferred reply language mode: {reply_mode}. Translation target language: {target_language}."
        f"{dialect_line}\n"
        "Respond ONLY with a valid JSON object matching:\n"
        '{\n'
        '  "reply": "<your natural reply in the chosen reply language>",\n'
        '  "reply_language": "<iraqi_arabic|kurdish_sorani|kurdish_kurmanji|english|msa>",\n'
        '  "translation": "<translation of your reply into the requested target_language>",\n'
        '  "dialect_notes": "<short note on vocabulary, register, or regional contrast, 1-2 sentences>"\n'
        '}'
    )
    msgs: List[Dict[str, str]] = [{"role": "system", "content": system}]
    for h in history[-12:]:
        role = h.get("role")
        content = (h.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            msgs.append({"role": role, "content": content[:1500]})
    msgs.append({"role": "user", "content": message})
    return chat_json(msgs, purpose="chat", temperature=0.4, max_tokens=700)


def game_commentary(
    turn_number: int,
    action: str,
    latest_text: str,
    cumulative_probs: Dict[str, float],
    top_tokens: Sequence[Dict[str, Any]],
    candidate: str,
    eliminated: Sequence[str],
    model_mode: str,
) -> Tuple[Dict[str, Any], str]:
    """Generate concise in-character commentary anchored strictly to real classifier scores."""
    top_str = ", ".join(f"{t.get('token')} ({t.get('weight'):.2f})" for t in top_tokens[:4]) or "none yet"
    prob_str = ", ".join(f"{k}: {v:.1%}" for k, v in sorted(cumulative_probs.items(), key=lambda x: -x[1]))
    system = (
        "You play a calm, witty Mesopotamian linguistic sleuth in a dialect-guessing game.\n"
        "Stay grounded ONLY in the classifier probabilities and token clues provided below. Never fabricate scores.\n"
        "Keep lines short (1-2 sentences), no emojis, no em-dashes.\n"
        "Respond ONLY with a valid JSON object:\n"
        '{\n'
        '  "character_line": "<reaction referencing real clue tokens or asking for one distinguishing phrase>",\n'
        '  "suggested_prompt": "<short natural question/prompt to elicit a distinguishing Iraqi clue>"\n'
        '}'
    )
    user = (
        f"Turn: {turn_number}\nAction: {action}\nModel mode: {model_mode}\n"
        f"Latest clue: {latest_text or '(none)'}\n"
        f"Leading candidate: {candidate}\n"
        f"Eliminated regions: {', '.join(eliminated) if eliminated else 'none'}\n"
        f"Probabilities: {prob_str}\n"
        f"Strongest tokens: {top_str}"
    )
    return chat_json(
        [{"role": "system", "content": system}, {"role": "user", "content": user}],
        purpose="game",
        temperature=0.5,
        max_tokens=260,
    )
