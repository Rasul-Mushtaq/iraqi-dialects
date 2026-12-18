import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, translateText } from "../api/client.js";
import { TRANSLATION_SAMPLES, TRANSLATION_TARGETS, targetByKey } from "../dialects.js";
import OpenRouterBanner from "./OpenRouterBanner.jsx";
import SpeakButton from "./SpeakButton.jsx";

export default function TranslatorPanel({ health }) {
  const [text, setText] = useState("");
  const [mode, setMode] = useState("natural");
  const [sourceLang, setSourceLang] = useState("auto");
  const [targets, setTargets] = useState(TRANSLATION_TARGETS.map((t) => t.key));
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [copiedKey, setCopiedKey] = useState("");
  const abortRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const toggleTarget = (key) => {
    setTargets((prev) => {
      if (prev.includes(key)) {
        return prev.length > 1 ? prev.filter((k) => k !== key) : prev;
      }
      return [...prev, key];
    });
  };

  const runTranslate = useCallback(
    async (inputText = text, modeOverride = mode) => {
      const clean = inputText.trim();
      if (!clean) return;
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setLoading(true);
      setError(null);
      try {
        const res = await translateText(
          { text: clean, source_language: sourceLang, targets, mode: modeOverride },
          { signal: ctrl.signal }
        );
        setResult(res);
      } catch (e) {
        if (e.name === "AbortError") return;
        setError({
          message: e.message || "Translation failed.",
          code: e instanceof ApiError ? e.code : "request_failed",
        });
      } finally {
        if (abortRef.current === ctrl) setLoading(false);
      }
    },
    [mode, sourceLang, targets, text]
  );

  const copyText = async (key, value) => {
    try {
      await navigator.clipboard.writeText(value);
      setCopiedKey(key);
      setTimeout(() => setCopiedKey((k) => (k === key ? "" : k)), 1400);
    } catch {
      setCopiedKey("");
    }
  };

  const configured = health?.openrouter_configured;

  return (
    <div>
      <OpenRouterBanner configured={configured} feature="The Sole Translator" />

      <div className="rounded-2xl border-2 border-ink bg-white p-5 sm:p-6">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <label htmlFor="translator-input" className="font-medium">
            Source text (Iraqi Arabic, Kurdish, or English)
          </label>
          <div className="flex flex-wrap items-center gap-2">
            <select
              aria-label="Source language"
              value={sourceLang}
              onChange={(e) => setSourceLang(e.target.value)}
              className="rounded-full border border-line bg-paper px-3 py-1 text-sm focus:border-ink focus:outline-none"
            >
              <option value="auto">Auto-detect source</option>
              <option value="Iraqi Arabic (Baghdadi)">Baghdadi</option>
              <option value="Iraqi Arabic (Southern)">Southern</option>
              <option value="Iraqi Arabic (Northern)">Northern (Moslawi)</option>
              <option value="MSA">MSA</option>
              <option value="Kurdish (Sorani)">Kurdish (Sorani)</option>
              <option value="Kurdish (Kurmanji)">Kurdish (Kurmanji)</option>
              <option value="English">English</option>
            </select>
            <div role="radiogroup" aria-label="Translation style" className="inline-flex rounded-full border border-line bg-paper p-0.5 text-sm">
              {[
                ["natural", "Natural"],
                ["literal", "Literal"],
              ].map(([m, label]) => (
                <button
                  key={m}
                  type="button"
                  role="radio"
                  aria-checked={mode === m}
                  onClick={() => {
                    setMode(m);
                    if (result && text.trim()) runTranslate(text, m);
                  }}
                  className={`rounded-full px-3 py-1 font-medium transition-colors ${
                    mode === m ? "bg-ink text-paper" : "text-muted hover:text-ink"
                  }`}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <textarea
          id="translator-input"
          dir="auto"
          rows={4}
          maxLength={3000}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => (e.ctrlKey || e.metaKey) && e.key === "Enter" && runTranslate()}
          placeholder="Write in Baghdadi, Southern, Moslawi, Sorani, Kurmanji, or English…"
          className="mt-3 w-full resize-y rounded-lg border border-line bg-paper px-4 py-3 text-lg leading-relaxed placeholder:text-muted/60 focus:border-ink focus:bg-white focus:outline-none"
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-1.5" aria-label="Target varieties">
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
          <button
            type="button"
            onClick={() => runTranslate()}
            disabled={!text.trim() || loading}
            className="rounded-full bg-ink px-6 py-2 font-medium text-paper transition-opacity disabled:opacity-30"
          >
            {loading ? "Translating…" : "Translate"}
          </button>
        </div>

        <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-line pt-3">
          <span className="text-xs text-muted">Samples:</span>
          {TRANSLATION_SAMPLES.map((s) => (
            <button
              key={s.label}
              type="button"
              onClick={() => {
                setText(s.text);
                runTranslate(s.text);
              }}
              className="rounded-full border border-line bg-paper px-3 py-1 text-xs hover:border-ink"
            >
              {s.label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div role="alert" className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-lg border-l-4 border-red-700 bg-red-50 px-4 py-3 text-sm text-red-900">
          <span>{error.message}</span>
          {error.code !== "missing_openrouter_key" && (
            <button type="button" onClick={() => runTranslate()} className="underline underline-offset-2">
              Retry
            </button>
          )}
        </div>
      )}

      {loading && (
        <div className="mt-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-3" aria-busy="true">
          {targets.slice(0, 6).map((k) => (
            <div key={k} className="rounded-xl border border-line bg-white p-4">
              <div className="skeleton-line h-4 w-24 rounded" />
              <div className="skeleton-line mt-4 h-6 w-full rounded" />
              <div className="skeleton-line mt-2 h-4 w-2/3 rounded" />
            </div>
          ))}
        </div>
      )}

      {!loading && result && (
        <div className="mt-6">
          <div className="mb-3 flex flex-wrap items-baseline justify-between gap-2 text-sm text-muted">
            <p>
              Detected source: <span className="font-medium text-ink">{result.detected_source}</span> ({result.mode})
            </p>
            <p>
              {result.model_used} in {result.inference_ms} ms
            </p>
          </div>
          {result.overall_note && (
            <p className="mb-4 rounded-lg border border-line bg-white px-4 py-2.5 text-sm text-muted">
              {result.overall_note}
            </p>
          )}

          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
            {Object.entries(result.translations).map(([key, item]) => {
              const meta = targetByKey[key] || { short: key, ar: "", dir: "auto", lang: "und", bcp47: "en-US", color: "#55534E" };
              return (
                <article
                  key={key}
                  className="flex flex-col justify-between rounded-xl border border-line border-t-4 bg-white p-4"
                  style={{ borderTopColor: meta.color }}
                >
                  <div>
                    <div className="flex items-baseline justify-between gap-2">
                      <h3 className="text-sm font-medium">{meta.key || key}</h3>
                      <span lang={meta.lang} className="text-xs text-muted">{meta.ar}</span>
                    </div>
                    <p
                      dir={meta.dir}
                      lang={meta.lang}
                      className={`mt-3 text-lg leading-relaxed ${meta.dir === "rtl" ? "text-right" : "text-left"}`}
                    >
                      {item.text || "(empty)"}
                    </p>
                    {item.note && <p className="mt-2 text-xs text-muted">{item.note}</p>}
                  </div>
                  <div className="mt-4 flex items-center justify-between gap-2 border-t border-line pt-3">
                    <SpeakButton
                      text={item.text}
                      language={key}
                      bcp47={meta.bcp47}
                      ttsBackend={health?.tts_backend || "browser"}
                      label="Read"
                      compact
                    />
                    <button
                      type="button"
                      onClick={() => copyText(key, item.text)}
                      disabled={!item.text}
                      className="rounded-full border border-line bg-white px-2.5 py-1 text-xs hover:border-ink disabled:opacity-35"
                    >
                      {copiedKey === key ? "Copied" : "Copy"}
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </div>
      )}

      {!loading && !result && !error && (
        <div className="mt-6 rounded-xl border border-dashed border-line bg-white/60 px-6 py-8 text-center text-sm text-muted">
          Enter a sentence above or pick a sample to compare Baghdadi, Southern, Northern, MSA, Sorani, Kurmanji, and English side by side.
        </div>
      )}
    </div>
  );
}
