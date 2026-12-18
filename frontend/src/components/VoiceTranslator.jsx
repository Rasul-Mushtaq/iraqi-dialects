import { useEffect, useRef, useState } from "react";
import { voiceTranslate } from "../api/client.js";
import { LANGUAGE_META, TRANSLATION_TARGETS, byKey, targetByKey } from "../dialects.js";
import AudioRecorder from "./AudioRecorder.jsx";
import LanguageBadge from "./LanguageBadge.jsx";
import OpenRouterBanner from "./OpenRouterBanner.jsx";
import SpeakButton from "./SpeakButton.jsx";
import StatusBanner from "./StatusBanner.jsx";

const DEFAULT_VOICE_TARGETS = ["Baghdadi", "Southern", "Northern", "Kurdish (Sorani)", "English"];

export default function VoiceTranslator({ health }) {
  const [targets, setTargets] = useState(DEFAULT_VOICE_TARGETS);
  const [mode, setMode] = useState("natural");
  const [autoSpeak, setAutoSpeak] = useState(false);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [lastClip, setLastClip] = useState(null);
  const [copiedKey, setCopiedKey] = useState("");
  const abortRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const toggleTarget = (key) => {
    setTargets((prev) => {
      if (prev.includes(key)) return prev.length > 1 ? prev.filter((k) => k !== key) : prev;
      return [...prev, key];
    });
  };

  const run = async (blob, filename) => {
    setLastClip({ blob, filename });
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    setError(null);
    try {
      const res = await voiceTranslate(
        blob,
        filename,
        { targetLanguages: targets, mode, dialectModel: "svm" },
        { signal: ctrl.signal }
      );
      setResult({ ...res, _runId: Date.now() });
    } catch (err) {
      if (err.name === "AbortError") return;
      setError(err);
    } finally {
      if (abortRef.current === ctrl) setLoading(false);
    }
  };

  const copy = async (key, content) => {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey((c) => (c === key ? "" : c)), 1800);
    } catch {
      /* ignore */
    }
  };

  const ttsBackend = health?.tts_backend || "browser";
  const detMeta = LANGUAGE_META[result?.detected_language] || LANGUAGE_META.unknown;
  const dialectColor = result?.predicted_dialect ? byKey[result.predicted_dialect]?.color || "#000" : "#55534E";
  const entries = Object.entries(result?.translation?.translations || {});

  return (
    <div className="space-y-4">
      <OpenRouterBanner configured={health?.openrouter_configured} feature="Voice translation" />

      <div className="grid gap-8 lg:grid-cols-[1fr_1.15fr]">
        <div className="space-y-4">
          <AudioRecorder
            onAnalyze={(blob, filename) => run(blob, filename)}
            loading={loading}
            result={result}
            analyzeLabel="Transcribe & translate"
            loadingLabel="Transcribing and translating..."
            showTranscriptToggle={false}
            showTranscriptOutput={false}
          />

          <div className="rounded-xl border border-line bg-white p-4 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-sm font-medium">Style</span>
              <div role="radiogroup" aria-label="Voice translation style" className="inline-flex rounded-full border border-line bg-paper p-0.5 text-xs">
                {["natural", "literal"].map((val) => (
                  <button
                    key={val}
                    type="button"
                    role="radio"
                    aria-checked={mode === val}
                    onClick={() => setMode(val)}
                    className={`rounded-full px-3 py-1 font-medium capitalize ${
                      mode === val ? "bg-ink text-paper" : "text-muted hover:text-ink"
                    }`}
                  >
                    {val}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <p className="mb-2 text-xs text-muted">Translate speech into</p>
              <div className="flex flex-wrap gap-1.5">
                {TRANSLATION_TARGETS.map((t) => {
                  const active = targets.includes(t.key);
                  return (
                    <button
                      key={t.key}
                      type="button"
                      aria-pressed={active}
                      onClick={() => toggleTarget(t.key)}
                      className={`rounded-full border px-2.5 py-1 text-xs transition-colors ${
                        active ? "border-ink bg-ink text-paper" : "border-line bg-white text-muted hover:border-ink"
                      }`}
                    >
                      {t.short}
                    </button>
                  );
                })}
              </div>
            </div>

            <label className="flex items-center gap-2 text-sm">
              <input
                type="checkbox"
                checked={autoSpeak}
                onChange={(e) => setAutoSpeak(e.target.checked)}
                className="h-4 w-4 accent-black"
              />
              Auto-read first translation after completion
            </label>
          </div>

          <StatusBanner error={error} onRetry={lastClip ? () => run(lastClip.blob, lastClip.filename) : undefined} />
        </div>

        <section aria-live="polite" className="space-y-4">
          {!result && !loading && (
            <div className="rounded-2xl border-2 border-line bg-white p-6 text-muted">
              <p className="text-lg font-medium text-ink">Voice translation pipeline</p>
              <p className="mt-2 text-sm">
                Record or upload speech in Iraqi Arabic, Kurdish, or English. The backend transcribes it with Whisper, detects the language and Iraqi region, and returns side-by-side translations with stage timings.
              </p>
            </div>
          )}

          {loading && (
            <div className="rounded-2xl border-2 border-ink bg-white p-6 space-y-3" aria-label="Processing audio">
              <div className="h-4 w-36 animate-pulse rounded bg-line" />
              <div className="h-8 w-full animate-pulse rounded bg-line" />
              <div className="h-24 w-full animate-pulse rounded bg-line" />
            </div>
          )}

          {!loading && result && (
            <>
              <div className="rounded-2xl border-2 border-ink bg-white p-5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <p className="text-sm font-medium">Transcript</p>
                  <LanguageBadge code={result.detected_language} />
                </div>
                <p dir={detMeta.dir} lang={detMeta.lang} className="mt-3 text-2xl leading-relaxed">
                  {result.transcript}
                </p>

                <div className="mt-4 flex flex-wrap items-center justify-between gap-3 border-t border-line pt-3 text-sm">
                  <div>
                    Dialect estimate:{" "}
                    <strong style={{ color: dialectColor }}>{result.predicted_dialect}</strong>{" "}
                    <span className="tabular-nums text-muted">
                      {Math.round((result.probabilities?.[result.predicted_dialect] ?? 0) * 100)}%
                    </span>
                    {result.is_uncertain && <span className="ml-2 text-xs text-muted">(uncertain)</span>}
                  </div>
                  <SpeakButton text={result.transcript} language={result.detected_language} ttsBackend={ttsBackend} compact />
                </div>

                {result.note && <p className="mt-2 text-xs text-muted">{result.note}</p>}

                {result.timings_ms && (
                  <div className="mt-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-muted tabular-nums">
                    <span>decode {result.timings_ms.decode ?? 0} ms</span>
                    <span>stt {result.timings_ms.stt ?? 0} ms</span>
                    <span>detect {result.timings_ms.detect ?? 0} ms</span>
                    <span>translate {result.timings_ms.translate ?? 0} ms</span>
                    <span className="font-medium text-ink">total {result.timings_ms.total ?? 0} ms</span>
                  </div>
                )}
              </div>

              <div className="grid gap-3 sm:grid-cols-2">
                {entries.map(([langKey, variant], idx) => {
                  const meta = targetByKey[langKey];
                  const dir = meta?.dir || "auto";
                  const lang = meta?.lang || "und";
                  const textVal = variant?.text || "";
                  return (
                    <article
                      key={langKey}
                      className="rounded-xl border border-line bg-white p-4"
                      style={{ borderTopWidth: "4px", borderTopColor: meta?.color || "#000" }}
                    >
                      <h3 className="text-sm font-medium">{langKey}</h3>
                      <p dir={dir} lang={lang} className={`mt-2 text-lg leading-relaxed ${dir === "rtl" ? "text-right" : "text-left"}`}>
                        {textVal}
                      </p>
                      {variant?.note && <p className="mt-2 text-xs text-muted">{variant.note}</p>}
                      <div className="mt-3 flex items-start justify-between gap-2 border-t border-line pt-2.5">
                        <SpeakButton
                          text={textVal}
                          language={langKey}
                          ttsBackend={ttsBackend}
                          compact
                          autoPlayKey={autoSpeak && idx === 0 ? result._runId : null}
                        />
                        <button
                          type="button"
                          onClick={() => copy(langKey, textVal)}
                          className="rounded-full border border-line px-2.5 py-1 text-xs hover:border-ink"
                        >
                          {copiedKey === langKey ? "Copied" : "Copy"}
                        </button>
                      </div>
                    </article>
                  );
                })}
              </div>
            </>
          )}
        </section>
      </div>
    </div>
  );
}
