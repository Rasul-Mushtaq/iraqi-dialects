# Iraqi Language & Dialect Hub

A full-stack workspace supporting **Iraqi Arabic** (`Baghdadi`, `Southern`, `Northern`, plus planned `Anbari` and `Middle_Euphrates` states), **Kurdish** (Sorani `ckb` and Kurmanji `kmr`), and **English**.

Local dialect classifiers (`LinearSVC` and Colab-ready `MARBERTv2`, plus `MFCC` and `Wav2Vec2-XLSR-53` audio pipelines) run independently on the backend with zero external API requirement. Translation, conversational tutoring, immediate voice translation, and optional AI commentary in the dialect-guesser game are powered server-side by **OpenRouter**.

## Scope & Honest Dialect States

| Class | Region | Status |
|---|---|---|
| `Baghdadi` | Central Iraq, Baghdad | Verified (`factlogic/iraqi-arabic-dialect-corpus-v2`, `baghdad`) |
| `Southern` | Basra, Nasiriyah, Amarah, Najaf | Verified (`factlogic/iraqi-arabic-dialect-corpus-v2`, `basra`) |
| `Northern` | Mosul (Moslawi / *qeltu* speech) | Verified (`factlogic/iraqi-arabic-dialect-corpus-v2`, `mosul`) |
| `Anbari` | Ramadi and western Iraq | Planned (candidate review CSV mined; awaiting verified labeled data) |
| `Middle_Euphrates` | Najaf, Karbala, Babil, Diwaniyah, Samawah | Planned (candidate review CSV mined; awaiting verified labeled data) |

When `backend/models/` has no trained weights for a requested engine, the API falls back cleanly (`marbert -> svm -> heuristic_demo`, `wav2vec2 -> mfcc -> Whisper + heuristic_demo`) and surfaces the active mode explicitly in both JSON responses and the UI.

## Core Features

1. **Dialect Identifier** (`POST /api/predict/text`, `POST /api/predict/batch`, `POST /api/predict/audio`): Regional dialect probabilities, uncertainty flags (`top < 0.50` or margin `< 0.12`), token attributions (SVM coefficient dot-products or MARBERT gradient x input), and a heuristic script/lexical language pre-check (`iraqi_arabic`, `kurdish_sorani`, `kurdish_kurmanji`, `english`).
2. **Sole Translator** (`POST /api/translate`): Side-by-side RTL/LTR translation across `Baghdadi`, `Southern`, `Northern`, `MSA`, `Kurdish (Sorani)`, `Kurdish (Kurmanji)`, and `English`, with natural vs. literal toggle, register notes, and one-click copy.
3. **Read Aloud / TTS** (`SpeakButton` + optional `POST /api/tts`): Uses browser `speechSynthesis` by default, with an optional server-side `edge-tts` adapter when installed. Surfaces clear disclosures when native Sorani or Kurmanji browser voices are unavailable.
4. **Immediate Voice Translation** (`POST /api/voice-translate`): Reuses `AudioRecorder` to run local Whisper STT (`faster-whisper` or `transformers` fallback), language/dialect detection, OpenRouter translation, optional auto-readout, and stage timings (`decode`, `stt`, `detect`, `translate`, `total`).
5. **Translating Chat Tutor** (`POST /api/chat`): Multi-turn Iraqi Arabic, Kurdish, and English tutor returning `reply`, `reply_language`, `translation`, `dialect_notes`, and optional `dialect_analysis`. Client history is bounded and validated server-side.
6. **Dialect Guesser Game** (`POST /api/game/turn`): Stateful Akinator-style Mesopotamian sleuth (`listening`, `thinking`, `guessing`, `celebrating`, `surprised`) using real `/api/predict/text` probabilities and token attributions, OpenRouter commentary (with honest local fallback when unconfigured), plus `Lock In Guess`, `Wrong, Try Another Clue`, and `Reset Round`.

## Verified 3-Class Benchmarks

Separate from heuristic/demo outputs:

| Model | Dataset | Accuracy | Balanced Acc | Macro-F1 | Per-Class F1 (`Baghdadi` / `Southern` / `Northern`) |
|---|---|---|---|---|---|
| TF-IDF + Calibrated LinearSVC (`C=0.5`) | 15k balanced (`5k`/class, `n=1500` test) | 0.7047 | 0.7047 | 0.7042 | 0.67 / 0.71 / 0.73 |
| TF-IDF (`min_df=3`) + Calibrated LinearSVC (`C=0.5`) | 90k balanced (`30k`/class, `min_words=4`, group split, `n=9243` test) | 0.7156 | 0.7157 | 0.7148 | 0.68 / 0.71 / 0.76 |
| `UBC-NLP/MARBERTv2` (class-weighted, fp16) | 90k balanced (`regional_iraqi.csv`) | Ready (Colab T4 GPU) | N/A | N/A | Train via `backend/ml/train_marbert_colab.py` |

Audio models (`MFCC` and `Wav2Vec2-XLSR-53`) are implemented in `backend/ml/train_audio_w2v2.py` and `backend/app/services/audio_inference.py`, pending labeled regional audio corpora.

## Setup & OpenRouter Configuration

Requirements: Python 3.10+, Node 18+, and `ffmpeg` on `PATH` (for browser WebM/OGG audio decoding).

### 1. Environment variables

Copy `backend/.env.example` to `backend/.env` (never commit `.env`):

```env
OPENROUTER_API_KEY=sk-or-...
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
OPENROUTER_CHAT_MODEL=openai/gpt-4o-mini
OPENROUTER_TRANSLATE_MODEL=openai/gpt-4o-mini
OPENROUTER_GAME_MODEL=openai/gpt-4o-mini
OPENROUTER_SITE_URL=http://localhost:5173
OPENROUTER_APP_NAME=Iraqi Language & Dialect Hub
```

When `OPENROUTER_API_KEY` is missing, `/api/translate`, `/api/chat`, and `/api/voice-translate` return structured HTTP `503` responses:

```json
{
  "code": "missing_openrouter_key",
  "detail": "OpenRouter is not configured. Set OPENROUTER_API_KEY in backend/.env and restart the backend.",
  "configured": false
}
```

### 2. Install & run locally

```bash
# Terminal 1: Backend
cd backend
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000

# Terminal 2: Frontend
cd frontend
npm install
npm run dev
```

- Frontend: `http://localhost:5173` (proxies `/api` to `:8000`)
- OpenAPI docs: `http://localhost:8000/docs`

### 3. Training & Expanding to a Verified 4th Region

Run from `backend/` with `.venv` active:

```bash
# 3-class balanced dataset (group split on thread_id) + SVM baseline
python -m ml.build_regional_csv --max-per-class 30000 --min-words 4
python -m ml.train_text_svm --data data/regional_iraqi.csv

# Optional: mine candidate pools for human review (no synthetic data)
python -m ml.mine_fourth_region

# After human verification (CSV with text,label columns):
python -m ml.build_regional_csv --max-per-class 30000 --min-words 4 --extra-csv data/verified_4th_region.csv
python -m ml.train_text_svm --data data/regional_iraqi.csv
```

Colab fine-tuning for MARBERTv2:

```bash
!pip install -q transformers datasets accelerate scikit-learn torch pandas numpy
!python train_marbert_colab.py --data regional_iraqi.csv --out models/marbert --epochs 5 --batch-size 32
!zip -r marbert_weights.zip models/marbert
```

Unzip locally so `backend/models/marbert/config.json` and weight files sit inside `backend/models/marbert/`.

### 4. Verification Checklist

```bash
# Backend tests (unittest; also compatible with pytest)
cd backend
.venv\Scripts\python.exe -m unittest discover -s tests -v

# Frontend production build
cd ../frontend
npm run build
```

## API Reference

- `GET /`: API metadata, docs, and health link.
- `GET /api/health`: active `labels`, loaded `models`, `mode`, `ffmpeg`, `openrouter_configured`, `tts_backend`, `whisper_available`.
- `POST /api/predict/text`: `{ text, model_type }` -> dialect probabilities, `is_uncertain`, `token_attributions`, `detected_language`, `model_used`, `mode`, `inference_ms`, `note`.
- `POST /api/predict/batch`: `{ texts, model_type }` (max 50) -> per-item predictions and summary counts.
- `POST /api/predict/audio`: multipart `{ file, model_type, transcribe }` -> dialect probabilities, `waveform_peaks`, `duration_sec`, `num_chunks`, `transcript`, `detected_language`.
- `POST /api/translate`: `{ text, source_language, targets, mode }` -> side-by-side translations with notes.
- `POST /api/voice-translate`: multipart `{ file, target_languages, source_language, mode, dialect_model }` -> STT + detect + translate + `timings_ms`.
- `POST /api/chat`: `{ message, history, target_language, reply_mode, include_dialect_analysis, dialect_model }` -> reply, translation, dialect notes, optional dialect analysis.
- `POST /api/game/turn`: `{ action, text, model_type, state }` -> pooled probabilities, top tokens, mood, commentary, and controls.
- `POST /api/tts`: optional `{ text, language, voice }` -> `audio/mpeg` when `edge-tts` is installed, else structured `503`.
