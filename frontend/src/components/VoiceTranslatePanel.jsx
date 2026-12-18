import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, voiceTranslate } from "../api/client.js";
import { LANGUAGE_META, TRANSLATION_TARGETS, getDialectMeta, targetByKey } from "../dialects.js";
import AudioRecorder from "./AudioRecorder.jsx";
import OpenRouterBanner from "./OpenRouterBanner.jsx";
import SpeakButton from "./SpeakButton.jsx";

export default function VoiceTranslatePanel({ health }) {
  const [targets, setTargets] = useState(["Baghdadi", "MSA", "Kurdish (Sorani)", "Kurdish (Kurmanji)", "English"]);
  const [mode, setMode] = useState("natural");
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const toggleTarget = (key) => {
    setTargets((prev) => {
      if (prev.includes(key)) return prev.length > 1 ? prev.filter((k) => k !== key) : prev;
      return [...prev, key];
    });
  };

  const handleAnalyze = useCallback(
    async (blob, filename) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setLoading(true);
      setError(null);
      try {
        const res = await voiceTranslate(
          {
            blob,
            filename,
            targetLanguages: targets,
            sourceLanguage: "auto",
            mode,
            dialectModel: health?.models?.marbert ? "marbert" : "svm",
          },
          { signal: ctrl.signal }
        );
        setResult(res);
        if (autoSpeak && typeof window !== "undefined" && window.speechSynthesis) {
          const firstKey = Object.keys(res.translation?.translations || {})[0];
          const firstText = firstKey ? res.translation.translations[firstKey]?.text : "";
          const meta = targetByKey[firstKey];
          if (firstText) {
            window.speechSynthesis.cancel();
            const utter = new SpeechSynthesisUtterance(firstText);
            utter.lang = meta?.bcp47 || "en-US";
            window.speechSynthesis.speak(utter);
          }
        }
      } catch (e) {
        if (e.name === "AbortError") return;
        setError({
          message: e.message || "Voice translation failed.",
          code: e instanceof ApiError ? e.code : "request_failed",
        });
      } finally {
        if (abortRef.current === ctrl) setLoading(false);
      }
    },
    [autoSpeak, health, mode, targets]
  );

  const langMeta = result?.detected_language ? LANGUAGE_META[result.detected_language] : null;
  const dialectMeta = result?.predicted_dialect ? getDialectMeta(result.predicted_dialect) : null;

  return (
    <div>
      <OpenRouterBanner configured={health?.openrouter_configured} feature="Immediate Voice Translation" />

      {health && !health.whisper_available && (
        <div role="status" className="mb-5 rounded-xl border border-line bg-white px-4 py-3 text-sm text-muted">
          No local Whisper runtime detected on the backend. Install <code className="text-xs">faster-whisper</code> or ensure <code className="text-xs">transformers</code> is available for speech-to-text.
        </div>
      )}

      <div className="grid gap-8 lg:grid-cols-[1.05fr_1fr]">
        <div>
          <AudioRecorder
            onAnalyze={handleAnalyze}
            loading={loading}
            result={null}
            showTranscribeToggle={false}
            actionLabel="Transcribe & translate"
            loadingLabel="Transcribing & translating…"
          >
            <div className="mt-4 space-y-3 border-t border-line pt-3">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="text-xs font-medium text-muted">Target varieties</span>
                <div className="flex items-center gap-3">
                  <select
                    aria-label="Translation style"
                    value={mode}
                    onChange={(e) => setMode(e.target.value)}
                    className="rounded-full border border-line bg-paper px-2.5 py-1 text-xs focus:border-ink focus:outline-none"
                  >
                    <option value="natural">Natural phrasing</option>
                    <option value="literal">Literal phrasing</option>
                  </select>
                  <label className="flex items-center gap-1.5 text-xs">
                    <input type="checkbox" checked={autoSpeak} onChange={(e) => setAutoSpeak(e.target.checked)} className="h-3.5 w-3.5 accent-black" />
                    Auto-read first output
                  </label>
                </div>
              </div>
              <div className="flex flex-wrap gap-1.5">
                {TRANSLATION_TARGETS.map((t) => {
                  const active = targets.includes(t.key);
                  return (
                    <button
                      key={t.key}
                      type="button"
                      onClick={() => toggleTarget(t.key)}
                      aria-pressed={active}
                      className={`rounded-full border px-2.5 py-1 text-xs font-medium transition-colors ${
                        active ? "border-ink bg-ink text-paper" : "border-line bg-white text-muted hover:border-ink"
                      }`}
                    >
                      {t.short}
                    </button>
                  );
                })}
              </div>
            </div>
          </AudioRecorder>

          {error && (
            <p role="alert" className="mt-4 border-l-4 border-red-700 bg-red-50 px-4 py-3 text-sm text-red-900">
              {error.message}
            </p>
          )}
        </div>

        <div className="space-y-4">
          {loading && (
            <div className="rounded-2xl border border-line bg-white p-6" aria-busy="true">
              <div className="skeleton-line h-5 w-40 rounded" />
              <div className="skeleton-line mt-4 h-12 w-full rounded" />
              <div className="skeleton-line mt-4 h-20 w-full rounded" />
            </div>
          )}

          {!loading && result && (
            <>
              <div className="rounded-2xl border-2 border-ink bg-white p-5">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-muted">
                  <span>Transcript</span>
                  <div className="flex flex-wrap items-center gap-2">
                    {langMeta && (
                      <span className="rounded-full border border-line bg-paper px-2.5 py-0.5 font-medium text-ink">
                        {langMeta.label}
                      </span>
                    )}
                    {dialectMeta && result.detected_language === "iraqi_arabic" && (
                      <span
                        className="rounded-full px-2.5 py-0.5 font-medium text-paper"
                        style={{ background: dialectMeta.color }}
                      >
                        {dialectMeta.key} {Math.round((result.probabilities?.[dialectMeta.key] ?? 0) * 100)}%
                      </span>
                    )}
                  </div>
                </div>
                <p dir="auto" className="mt-3 text-xl leading-relaxed">
                  {result.transcript}
                </p>
                {result.timings_ms && (
                  <div className="mt-4 flex flex-wrap gap-x-4 gap-y-1 border-t border-line pt-3 text-xs text-muted tabular-nums">
                    <span>Decode {result.timings_ms.decode} ms</span>
                    <span>STT {result.timings_ms.stt} ms</span>
                    <span>Detect {result.timings_ms.detect} ms</span>
                    <span>Translate {result.timings_ms.translate} ms</span>
                    <span className="font-medium text-ink">Total {result.timings_ms.total} ms</span>
                  </div>
                )}
                {result.note && <p className="mt-2 text-xs text-muted">{result.note}</p>}
              </div>

              <div className="space-y-3">
                {Object.entries(result.translation?.translations || {}).map(([key, item]) => {
                  const meta = targetByKey[key] || { dir: "auto", lang: "und", bcp47: "en-US", color: "#55534E" };
                  return (
                    <article
                      key={key}
                      className="rounded-xl border border-line border-l-4 bg-white p-4"
                      style={{ borderLeftColor: meta.color }}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <h3 className="text-sm font-medium">{key}</h3>
                        <SpeakButton
                          text={item.text}
                          language={key}
                          bcp47={meta.bcp47}
                          ttsBackend={health?.tts_backend || "browser"}
                          label="Listen"
                          compact
                        />
                      </div>
                      <p dir={meta.dir} lang={meta.lang} className={`mt-2 text-lg leading-relaxed ${meta.dir === "rtl" ? "text-right" : "text-left"}`}>
                        {item.text}
                      </p>
                      {item.note && <p className="mt-1 text-xs text-muted">{item.note}</p>}
                    </article>
                  );
                })}
              </div>
            </>
          )}

          {!loading && !result && (
            <div className="rounded-2xl border border-dashed border-line bg-white/60 p-8 text-center text-sm text-muted">
              Record or drop a short clip to run speech-to-text, language and dialect detection, and multi-variety translation in one pass.
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
