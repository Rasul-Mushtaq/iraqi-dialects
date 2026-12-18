import { useEffect, useRef, useState } from "react";
import { fetchTtsAudio } from "../api/client.js";
import { LANGUAGE_META, targetByKey } from "../dialects.js";

function stopAllSpeech() {
  if (typeof window !== "undefined" && "speechSynthesis" in window) {
    window.speechSynthesis.cancel();
  }
}

function resolveBcp47(language) {
  const t = targetByKey[language];
  if (t?.bcp47) return t.bcp47;
  const m = LANGUAGE_META[String(language || "").toLowerCase()];
  if (m?.bcp47) return m.bcp47;
  return "ar-IQ";
}

function pickBrowserVoice(code) {
  if (typeof window === "undefined" || !("speechSynthesis" in window)) return { voice: null, exact: false };
  const voices = window.speechSynthesis.getVoices() || [];
  if (!voices.length) return { voice: null, exact: false };
  const lower = (code || "").toLowerCase();
  const base = lower.split("-")[0];

  const exact = voices.find((v) => v.lang.toLowerCase() === lower);
  if (exact) return { voice: exact, exact: true };

  if (base === "ckb" || base === "kmr" || base === "ku") {
    const kurd = voices.find((v) => {
      const vl = v.lang.toLowerCase();
      return vl.startsWith("ckb") || vl.startsWith("kmr") || vl.startsWith("ku");
    });
    if (kurd) return { voice: kurd, exact: true };
    const fallback =
      base === "ckb"
        ? voices.find((v) => v.lang.toLowerCase().startsWith("ar"))
        : voices.find((v) => v.lang.toLowerCase().startsWith("tr") || v.lang.toLowerCase().startsWith("en"));
    return { voice: fallback || null, exact: false };
  }

  const family = voices.find((v) => v.lang.toLowerCase().startsWith(base));
  return { voice: family || null, exact: Boolean(family) };
}

export default function SpeakButton({
  text,
  language = "Baghdadi",
  ttsBackend = "browser",
  compact = false,
  className = "",
  label = "Listen",
  autoPlayKey = null,
}) {
  const [speaking, setSpeaking] = useState(false);
  const [note, setNote] = useState("");
  const audioRef = useRef(null);
  const lastAutoRef = useRef(null);

  const langCode = resolveBcp47(language);
  const isKurdish = langCode === "ckb" || langCode === "kmr";

  const stop = () => {
    stopAllSpeech();
    if (audioRef.current) {
      audioRef.current.pause();
      URL.revokeObjectURL(audioRef.current.src);
      audioRef.current = null;
    }
    setSpeaking(false);
  };

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === "Escape") stop();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      stop();
    };
  }, []);

  const speakWithBrowser = () => {
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setNote("Browser speech synthesis is unavailable.");
      return;
    }
    stopAllSpeech();
    const utter = new SpeechSynthesisUtterance(text);
    const { voice, exact } = pickBrowserVoice(langCode);
    utter.lang = voice?.lang || langCode;
    if (voice) utter.voice = voice;
    utter.rate = 0.96;

    if (isKurdish && !exact) {
      setNote(
        voice
          ? `No native ${language} browser voice installed. Using ${voice.lang} fallback.`
          : `No native ${language} voice is installed in this browser.`
      );
    } else if (!voice && !exact) {
      setNote(`No ${langCode} voice found in this browser; using default voice.`);
    } else {
      setNote("");
    }

    utter.onstart = () => setSpeaking(true);
    utter.onend = () => setSpeaking(false);
    utter.onerror = () => {
      setSpeaking(false);
      setNote("Voice playback failed in this browser.");
    };
    window.speechSynthesis.speak(utter);
  };

  const speak = async () => {
    if (!text?.trim()) return;
    if (speaking) {
      stop();
      return;
    }
    setNote("");

    if (ttsBackend === "edge-tts") {
      try {
        setSpeaking(true);
        const blob = await fetchTtsAudio({ text, language });
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        audioRef.current = audio;
        audio.onended = () => {
          URL.revokeObjectURL(url);
          audioRef.current = null;
          setSpeaking(false);
        };
        audio.onerror = () => {
          URL.revokeObjectURL(url);
          audioRef.current = null;
          setSpeaking(false);
          speakWithBrowser();
        };
        await audio.play();
        return;
      } catch {
        setSpeaking(false);
      }
    }

    speakWithBrowser();
  };

  useEffect(() => {
    if (autoPlayKey && autoPlayKey !== lastAutoRef.current && text?.trim()) {
      lastAutoRef.current = autoPlayKey;
      speak();
    }
  }, [autoPlayKey, text]);

  return (
    <span className={`inline-flex flex-col items-start gap-1 ${className}`}>
      <button
        type="button"
        onClick={speak}
        disabled={!text?.trim()}
        aria-label={speaking ? "Stop reading aloud" : `Read aloud in ${language}`}
        aria-pressed={speaking}
        className={`inline-flex items-center gap-1.5 rounded-full border transition-colors disabled:opacity-35 ${
          speaking ? "border-ink bg-ink text-paper" : "border-line bg-white text-ink hover:border-ink"
        } ${compact ? "px-2.5 py-1 text-xs" : "px-3 py-1.5 text-sm"}`}
      >
        <svg viewBox="0 0 20 20" className={compact ? "h-3.5 w-3.5" : "h-4 w-4"} fill="none" stroke="currentColor" strokeWidth="1.75" aria-hidden="true">
          {speaking ? (
            <rect x="6" y="6" width="8" height="8" rx="1.5" fill="currentColor" stroke="none" />
          ) : (
            <>
              <path d="M3.5 8v4h3l4 3.5V4.5l-4 3.5h-3Z" strokeLinejoin="round" />
              <path d="M13.5 7.2a4 4 0 0 1 0 5.6" strokeLinecap="round" />
              <path d="M15.8 5a7 7 0 0 1 0 10" strokeLinecap="round" />
            </>
          )}
        </svg>
        <span>{speaking ? "Stop" : label}</span>
      </button>
      {note && <span className="max-w-xs text-[11px] leading-snug text-muted">{note}</span>}
    </span>
  );
}
