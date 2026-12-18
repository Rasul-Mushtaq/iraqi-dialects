"""API and inference unit tests for the Iraqi Language & Dialect Hub backend.

Run from backend/:
    python -m unittest discover -s tests -v
(Also compatible with pytest when installed: `pytest -v`.)
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from fastapi import HTTPException  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402

from app.main import health, root  # noqa: E402
from app.routers import language as lang_router  # noqa: E402
from app.routers import text_predict  # noqa: E402
from app.schemas import (  # noqa: E402
    ChatRequest,
    GameTurnRequest,
    TextBatchPredictRequest,
    TextPredictRequest,
    TranslateRequest,
    TTSRequest,
)
from app.services.lang_detect import detect_language  # noqa: E402
from app.services.preprocessing import LABELS, normalize_text  # noqa: E402
from app.services.text_inference import assess_uncertainty, text_service  # noqa: E402
from ml.evaluate import class_weights, hf_compute_metrics  # noqa: E402


class PreprocessingAndDetectionTests(unittest.TestCase):
    def test_normalize_preserves_iraqi_letters_and_latin(self):
        out = normalize_text("أإآ هسهههه چا گال پنچر ڤيديو OK https://example.com @user")
        self.assertIn("هسهه", out)
        for ch in ("چ", "گ", "پ", "ڤ"):
            self.assertIn(ch, out)
        self.assertIn("OK", out)
        self.assertNotIn("https://", out)
        self.assertNotIn("@user", out)

    def test_language_precheck(self):
        self.assertEqual(detect_language("شلونك عيني؟ هسه دا اروح للشغل")[0], "iraqi_arabic")
        self.assertEqual(detect_language("سڵاو، چۆنی؟ ئەمڕۆ زۆر خۆشە")[0], "kurdish_sorani")
        self.assertEqual(detect_language("Silav heval, tu çawa yî?")[0], "kurdish_kurmanji")
        self.assertEqual(detect_language("Hello, please translate this sentence.")[0], "english")

    def test_uncertainty_thresholds(self):
        self.assertEqual(assess_uncertainty({"Baghdadi": 0.45, "Southern": 0.35, "Northern": 0.20}), (True, "low_confidence"))
        self.assertEqual(assess_uncertainty({"Baghdadi": 0.52, "Southern": 0.45, "Northern": 0.03}), (True, "close_regions"))
        self.assertEqual(assess_uncertainty({"Baghdadi": 0.72, "Southern": 0.20, "Northern": 0.08}), (False, None))

    def test_dynamic_evaluate_helpers(self):
        w4 = class_weights([0, 0, 1, 2, 3], num_classes=4)
        self.assertEqual(len(w4), 4)
        self.assertTrue((w4 > 0).all())
        m = hf_compute_metrics(([[5, 0, 0, 0], [0, 0, 0, 5]], [0, 3]), labels=["Baghdadi", "Southern", "Northern", "Anbari"])
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["macro_f1"], 1.0)


class EndpointContractTests(unittest.TestCase):
    def test_root_and_health(self):
        r = root()
        self.assertEqual(r["health"], "/api/health")
        h = health()
        self.assertEqual(h.status, "ok")
        self.assertIsInstance(h.labels, list)
        self.assertTrue(set(LABELS).issubset(set(h.labels)))
        self.assertIsInstance(h.openrouter_configured, bool)
        self.assertIn(h.tts_backend, ("browser", "edge-tts"))

    def test_predict_text_and_empty_rejection(self):
        res = text_predict.predict_text(TextPredictRequest(text="شنو هسه دا اروح للشغل", model_type="svm"))
        self.assertIn(res.predicted_dialect, res.probabilities)
        self.assertEqual(res.detected_language, "iraqi_arabic")
        with self.assertRaises(HTTPException) as ctx:
            text_predict.predict_text(TextPredictRequest(text="   ", model_type="svm"))
        self.assertEqual(ctx.exception.status_code, 422)

    def test_predict_batch_leading_invalid_item_keeps_real_model_metadata(self):
        res = text_predict.predict_batch(TextBatchPredictRequest(texts=["   ", "يمه شبيك ضايج؟"], model_type="svm"))
        self.assertEqual(res.total, 2)
        self.assertIsNotNone(res.results[0].error)
        expected_model, expected_mode = text_service._resolve_active_model("svm")  # noqa: SLF001
        self.assertEqual(res.results[0].model_used, expected_model)
        self.assertEqual(res.results[0].mode, expected_mode)
        self.assertIsNone(res.results[1].error)

    def test_missing_openrouter_key_returns_structured_503(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=False):
            resp = lang_router.translate(TranslateRequest(text="Hello"))
            self.assertIsInstance(resp, JSONResponse)
            self.assertEqual(resp.status_code, 503)
            body = json.loads(resp.body.decode("utf-8"))
            self.assertEqual(body["code"], "missing_openrouter_key")
            self.assertFalse(body["configured"])

            chat_resp = lang_router.chat(ChatRequest(message="Hi"))
            self.assertIsInstance(chat_resp, JSONResponse)
            self.assertEqual(chat_resp.status_code, 503)
            self.assertEqual(json.loads(chat_resp.body.decode("utf-8"))["code"], "missing_openrouter_key")

    def test_game_turn_full_cycle_without_openrouter(self):
        with patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}, clear=False):
            t1 = lang_router.game_turn(GameTurnRequest(action="clue", text="ايش قلتو؟ أنا رحتو للسوق", model_type="svm"))
            self.assertEqual(t1.turn_number, 1)
            self.assertEqual(t1.commentary_source, "local_fallback")
            self.assertIsNotNone(t1.candidate)

            t2 = lang_router.game_turn(
                GameTurnRequest(
                    action="reject_guess",
                    model_type="svm",
                    state={
                        "turn_number": t1.turn_number,
                        "probabilities": t1.probabilities,
                        "eliminated": t1.eliminated,
                        "clues": t1.clues,
                    },
                )
            )
            self.assertEqual(t2.mood, "surprised")
            self.assertIn(t1.candidate, t2.eliminated)

            t3 = lang_router.game_turn(GameTurnRequest(action="reset"))
            self.assertEqual(t3.turn_number, 0)
            self.assertEqual(t3.status, "reset")

    def test_tts_unavailable_returns_503_when_edge_tts_missing(self):
        with patch("app.services.tts.edge_tts_installed", return_value=False):
            resp = asyncio.run(lang_router.synthesize_tts(TTSRequest(text="شلونك", language="Baghdadi")))
            self.assertIsInstance(resp, JSONResponse)
            self.assertEqual(resp.status_code, 503)
            self.assertEqual(json.loads(resp.body.decode("utf-8"))["code"], "tts_backend_unavailable")

    def test_mocked_translate_response(self):
        fake = {
            "detected_source": "Baghdadi Iraqi Arabic",
            "translations": {
                "Baghdadi": {"text": "هسه دا اروح", "note": "Progressive da."},
                "English": {"text": "I am going now", "note": ""},
            },
            "overall_note": "Informal everyday register.",
        }
        with patch("app.services.openrouter.translate_text", return_value=(fake, "openai/gpt-4o-mini")):
            res = lang_router.translate(TranslateRequest(text="هسه دا اروح", targets=["Baghdadi", "English"]))
            self.assertEqual(res.detected_source, "Baghdadi Iraqi Arabic")
            self.assertEqual(res.translations["English"].text, "I am going now")


if __name__ == "__main__":
    unittest.main()
