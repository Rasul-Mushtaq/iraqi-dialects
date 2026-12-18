"""Optional server-side TTS adapter using edge-tts when installed.

If edge-tts is not installed, the backend reports tts_backend="browser" in /api/health and returns
HTTP 503 with code="tts_backend_unavailable" from POST /api/tts so the frontend cleanly uses
zero-config browser speechSynthesis.
"""
from __future__ import annotations

import importlib.util
from typing import Dict, Optional

# Honest mapping to Microsoft Edge neural voices where available.
# Note: Kurmanji and Sorani do not have dedicated ar-IQ/ku-IQ neural voices in all edge-tts releases;
# callers receive explicit metadata when a fallback voice would be used.
VOICE_MAP: Dict[str, str] = {
    "Baghdadi": "ar-IQ-BasselNeural",
    "Southern": "ar-IQ-RanaNeural",
    "Northern": "ar-IQ-BasselNeural",
    "MSA": "ar-SA-HamedNeural",
    "iraqi_arabic": "ar-IQ-BasselNeural",
    "English": "en-US-JennyNeural",
    "english": "en-US-JennyNeural",
}


class TTSUnavailableError(RuntimeError):
    def __init__(self, message: str, code: str = "tts_backend_unavailable") -> None:
        super().__init__(message)
        self.code = code


def edge_tts_installed() -> bool:
    return importlib.util.find_spec("edge_tts") is not None


def backend_name() -> str:
    return "edge-tts" if edge_tts_installed() else "browser"


def resolve_voice(language: str, override: Optional[str] = None) -> Optional[str]:
    if override and override.strip():
        return override.strip()
    return VOICE_MAP.get(language)


async def synthesize_mp3(text: str, language: str, voice_override: Optional[str] = None) -> bytes:
    if not edge_tts_installed():
        raise TTSUnavailableError(
            "Server-side edge-tts is not installed. Use browser speechSynthesis or install edge-tts in backend/.venv."
        )
    voice = resolve_voice(language, voice_override)
    if not voice:
        raise TTSUnavailableError(
            f"No dedicated server neural voice is configured for '{language}'. Use browser speechSynthesis.",
            code="tts_voice_unavailable",
        )
    import edge_tts  # type: ignore

    comm = edge_tts.Communicate(text=text, voice=voice)
    chunks = []
    async for chunk in comm.stream():
        if chunk.get("type") == "audio":
            chunks.append(chunk["data"])
    audio = b"".join(chunks)
    if not audio:
        raise TTSUnavailableError("edge-tts returned no audio bytes.", code="tts_synthesis_failed")
    return audio
