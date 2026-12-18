"""Fast, deterministic language pre-check for Iraqi Arabic, Kurdish (Sorani/Kurmanji), and English.

Runs locally with zero LLM calls so the Identifier, voice, chat, and game flows can immediately
distinguish Iraqi Arabic from Kurdish and English alongside regional dialect probabilities.
"""
from __future__ import annotations

import re
from typing import Dict, Tuple

# Unique Sorani (Central Kurdish) Arabic-script letters not standard in Iraqi Arabic
_SORANI_CHARS = frozenset("ڵڕێۆەھ")
# Kurmanji Hawar Latin diacritics
_KURMANJI_DIACRITICS = frozenset("êîûçşÊÎÛÇŞ")

_ARABIC_CHAR_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_CHAR_RE = re.compile(r"[A-Za-z\u00C0-\u024F]")
_WORD_RE = re.compile(r"[\w\u0600-\u06FF\u00C0-\u024F]+")

_SORANI_WORDS = {
    "سڵاو", "سلآو", "چۆنی", "باشی", "سوپاس", "بەخێربێیت", "زۆر", "باش", "نازانم",
    "من", "تۆ", "ئێمە", "ئێوە", "ئەوان", "ئەو", "کە", "بۆ", "لە", "لەگەڵ",
    "چییە", "کێ", "کوێ", "کەی", "چۆن", "بەڵێ", "نەخێر", "ئەگەر", "بەڵام",
    "دەکەم", "دەچم", "دەمەوێت", "هەیە", "نییە", "ئەمڕۆ", "بەیانی", "دوێنێ",
    "ماڵ", "ئاو", "نان", "شار", "کوردستان", "هەولێر", "سلێمانی", "دهۆک", "کرکوک",
    "گیان", "برا", "خوشک", "دایک", "باوک", "دڵ", "سەر", "چاو",
}

_KURMANJI_WORDS = {
    "silav", "slaw", "slav", "choni", "coni", "cawa", "çawa", "yî", "yi", "başî", "basi",
    "spas", "sipas", "ez", "tu", "ew", "em", "hûn", "hun", "li", "ji", "bi", "bo",
    "ne", "erê", "ere", "na", "çi", "ci", "kî", "ki", "kengî", "kengi", "ku", "çima",
    "dixwazim", "dikim", "diçim", "heye", "tune", "îro", "iro", "sibê", "sibe", "duh",
    "mal", "av", "nan", "bajar", "kurdistan", "hewlêr", "dihok", "amed", "ziman", "heval",
    "gellek", "gelek", "xweş", "xwes", "baş", "bas", "sax", "bî", "ser", "çavan", "zanim",
    "nizanim", "navê", "nave", "min", "te",
}

_IRAQI_ARABIC_WORDS = {
    "شلونك", "شلونكم", "شلونج", "هسه", "هسة", "هسا", "هسع", "شنو", "شنهو", "شكو",
    "ماكو", "اكو", "هواية", "هوايه", "يمعود", "اغاتي", "عيني", "گاعد", "كاعد",
    "دا", "ديروح", "اريد", "لعد", "باچر", "باجر", "وكت", "چا", "يمه", "شبيك",
    "ضايج", "هلبت", "ويانه", "وياك", "وياي", "احنه", "البارحة", "البارحه",
    "ايش", "قلتو", "رحتو", "شفتو", "كنتو", "اكلتو", "لقيتو", "هيكي", "كتيغ",
    "خوما", "اشچان", "اني", "انت", "انته", "هوه", "هيه", "بس", "مو", "يعني",
    "والله", "الله", "بغداد", "بصرة", "بصره", "موصل", "نجف", "كربلاء", "انبار",
    "رمادي", "العراق", "عراقي", "زين", "زينة", "ماشي", "خوش", "تريد", "وين",
    "ليش", "گال", "قال", "راح", "جيت", "تعال", "خلي", "چلب", "بيك", "فدوة",
}

_ENGLISH_STOPWORDS = {
    "the", "is", "are", "was", "were", "am", "be", "been", "to", "of", "and", "a", "an",
    "in", "on", "at", "for", "with", "that", "this", "it", "you", "i", "we", "they", "he",
    "she", "my", "your", "our", "their", "what", "where", "when", "why", "how", "who",
    "can", "could", "would", "should", "do", "does", "did", "have", "has", "had", "not",
    "hello", "hi", "hey", "thanks", "thank", "please", "good", "morning", "evening",
    "want", "going", "need", "like", "love", "from", "about", "there", "here", "translate",
    "iraq", "iraqi", "dialect", "kurdish", "english", "arabic", "sentence", "word", "mean",
}

_DISPLAY_NAMES: Dict[str, str] = {
    "iraqi_arabic": "Iraqi Arabic",
    "kurdish_sorani": "Kurdish (Sorani)",
    "kurdish_kurmanji": "Kurdish (Kurmanji)",
    "english": "English",
    "msa": "Modern Standard Arabic",
    "unknown": "Unknown",
}


def language_display_name(code: str) -> str:
    return _DISPLAY_NAMES.get((code or "").strip().lower(), "Unknown")


def detect_language(text: str) -> Tuple[str, float]:
    """Return (language_code, confidence) where language_code is one of:
    'iraqi_arabic', 'kurdish_sorani', 'kurdish_kurmanji', 'english', or 'unknown'.
    """
    raw = (text or "").strip()
    if not raw:
        return "unknown", 0.0

    ar_chars = len(_ARABIC_CHAR_RE.findall(raw))
    lat_chars = len(_LATIN_CHAR_RE.findall(raw))
    total_alpha = ar_chars + lat_chars
    if total_alpha == 0:
        return "unknown", 0.0

    words = [w.lower() for w in _WORD_RE.findall(raw)]
    word_set = set(words)

    sorani_char_hits = sum(1 for ch in raw if ch in _SORANI_CHARS)
    kurmanji_char_hits = sum(1 for ch in raw if ch in _KURMANJI_DIACRITICS)
    sorani_word_hits = len(word_set & _SORANI_WORDS)
    kurmanji_word_hits = len(word_set & _KURMANJI_WORDS)
    iraqi_word_hits = len(word_set & _IRAQI_ARABIC_WORDS)
    english_word_hits = len(word_set & _ENGLISH_STOPWORDS)

    ar_ratio = ar_chars / total_alpha
    scores: Dict[str, float] = {
        "iraqi_arabic": 0.0,
        "kurdish_sorani": 0.0,
        "kurdish_kurmanji": 0.0,
        "english": 0.0,
    }

    if ar_chars > 0:
        scores["iraqi_arabic"] += 1.2 * ar_ratio
        scores["kurdish_sorani"] += 0.25 * ar_ratio
        if iraqi_word_hits > 0:
            scores["iraqi_arabic"] += min(4.0, iraqi_word_hits * 1.1)
        if "چ" in raw or "گ" in raw:
            scores["iraqi_arabic"] += 0.65
            scores["kurdish_sorani"] += 0.35
        if sorani_char_hits > 0:
            scores["kurdish_sorani"] += min(5.0, 1.4 + sorani_char_hits * 0.9)
        if sorani_word_hits > 0:
            scores["kurdish_sorani"] += min(4.5, sorani_word_hits * 1.35)

    if lat_chars > 0:
        lat_ratio = lat_chars / total_alpha
        scores["english"] += 1.0 * lat_ratio
        if kurmanji_char_hits > 0:
            scores["kurdish_kurmanji"] += min(5.0, 1.6 + kurmanji_char_hits * 1.1)
        if kurmanji_word_hits > 0:
            scores["kurdish_kurmanji"] += min(5.0, kurmanji_word_hits * 1.4)
        if english_word_hits > 0:
            scores["english"] += min(4.5, english_word_hits * 1.05)

    best_code = max(scores, key=scores.get)
    total_score = sum(scores.values()) or 1.0
    confidence = round(min(0.99, max(0.35, scores[best_code] / total_score)), 3)
    return best_code, confidence
