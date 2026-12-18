import { useEffect, useRef, useState } from "react";
import { translateText } from "../api/client.js";
import { TRANSLATION_SAMPLES, TRANSLATION_TARGETS, targetByKey } from "../dialects.js";
import LanguageBadge from "./LanguageBadge.jsx";
import OpenRouterBanner from "./OpenRouterBanner.jsx";
import SpeakButton from "./SpeakButton.jsx";
import StatusBanner from "./StatusBanner.jsx";

const DEFAULT_KEYS = TRANSLATION_TARGETS.map((t) => t.key);

export default function SoleTranslator({ health }) {
  const [text, setText] = useState("");
  const [mode, setMode] = useState("natural");
  const [targets, setTargets] = useState(DEFAULT_KEYS);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [copiedKey, setCopiedKey] = useState("");
  const abortRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const toggleTarget = (key) => {
    setTargets((prev) => {
      if (prev.includes(key)) return prev.length > 1 ? prev.filter((k) => k !== key) : prev;
      return [...prev, key];
    });
  };

  const run = async (overrideText, overrideMode) => {
    const input = (overrideText ?? text).trim();
    if (!input) return;
    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    setError(null);
    try {
      const res = await translateText(
        { text: input, targets, mode: overrideMode ?? mode },
        { signal: ctrl.signal }
      );
      setResult(res);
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
      /* ignore clipboard denial */
    }
  };

  const canSubmit = text.trim().length > 0 && !loading;
  const ttsBackend = health?.tts_backend || "browser";

  return (
    <div className="space-y-6">
      <OpenRouterBanner configured={health?.openrouter_configured} feature="Translation" />

      <div className="rounded-2xl border-2 border-ink bg-white p-5 sm:p-6">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
          <label htmlFor="translate-input" className="font-medium">
            Translate across Iraqi Arabic, MSA, Kurdish, and English
          </label>
          <div role="radiogroup" aria-label="Translation style" className="inline-flex rounded-full border border-line bg-paper p-0.5 text-sm">
            {[
              ["natural", "Natural"],
              ["literal", "Literal"],
            ].map(([val, lab]) => (
              <button
                key={val}
                type="button"
                role="radio"
                aria-checked={mode === val}
                onClick={() => {
                  setMode(val);
                  if (result && text.trim()) run(text, val);
                }}
                className={`rounded-full px-3.5 py-1 font-medium transition-colors ${
                  mode === val ? "bg-ink text-paper" : "text-muted hover:text-ink"
                }`}
              >
                {lab}
              </button>
            ))}
          </div>
        </div>

        <textarea
          id="translate-input"
          dir="auto"
          rows={3}
          maxLength={3000}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => (e.ctrlKey || e.metaKey) && e.key === "Enter" && canSubmit && run()}
          placeholder="Write in Iraqi Arabic, Kurdish (Sorani or Kurmanji), or English..."
          className="w-full resize-y rounded-lg border-2 border-ink bg-paper/40 px-4 py-3 text-lg leading-relaxed placeholder:text-muted/60 focus:outline-none focus-visible:ring-4 focus-visible:ring-lapis/30"
        />

        <div className="mt-4">
          <p className="mb-2 text-xs text-muted">Target languages (select 1 to 7)</p>
          <div className="flex flex-wrap gap-2">
            {TRANSLATION_TARGETS.map((t) => {
              const active = targets.includes(t.key);
              return (
                <button
                  key={t.key}
                  type="button"
                  aria-pressed={active}
                  onClick={() => toggleTarget(t.key)}
                  className={`rounded-full border px-3 py-1 text-sm transition-colors ${
                    active ? "border-ink bg-ink text-paper" : "border-line bg-white text-muted hover:border-ink hover:text-ink"
                  }`}
                >
                  <span
                    className="mr-1.5 inline-block h-2 w-2 rounded-full"
                    style={{ background: active ? "#FAFAF7" : t.color }}
                    aria-hidden="true"
                  />
                  {t.short}
                </button>
              );
            })}
          </div>
        </div>

        <div className="mt-5 flex flex-wrap items-center justify-between gap-3">
          <span className="text-sm text-muted">{text.length} / 3000, Ctrl+Enter to translate</span>
          <button
            type="button"
            onClick={() => run()}
            disabled={!canSubmit}
            className="rounded-full bg-ink px-6 py-2.5 font-medium text-paper transition-opacity disabled:opacity-30"
          >
            {loading ? "Translating..." : "Translate"}
          </button>
        </div>

        <div className="mt-5 border-t border-line pt-4">
          <p className="mb-2 text-xs text-muted">Try a sample</p>
          <div className="flex flex-wrap gap-2">
            {TRANSLATION_SAMPLES.map((s) => (
              <button
                key={s.label}
                type="button"
                disabled={loading}
                onClick={() => {
                  setText(s.text);
                  run(s.text);
                }}
                className="rounded-lg border border-line bg-paper px-3 py-1.5 text-sm hover:border-ink disabled:opacity-50"
              >
                {s.label}
              </button>
            ))}
          </div>
        </div>

        <StatusBanner error={error} onRetry={() => run()} />
      </div>

      {loading && (
        <div className="grid gap-4 md:grid-cols-2" aria-label="Loading translations">
          {targets.slice(0, 4).map((k) => (
            <div key={k} className="rounded-xl border border-line bg-white p-5 space-y-3">
              <div className="h-4 w-32 animate-pulse rounded bg-line" />
              <div className="h-6 w-full animate-pulse rounded bg-line" />
              <div className="h-6 w-3/4 animate-pulse rounded bg-line" />
            </div>
          ))}
        </div>
      )}

      {!loading && result && (
        <section aria-live="polite">
          <div className="mb-3 flex flex-wrap items-center justify-between gap-2 text-sm text-muted">
            <div className="flex flex-wrap items-center gap-2">
              <span>Detected source:</span>
              <LanguageBadge code={result.detected_source} />
              <span>({result.mode})</span>
            </div>
            <span>
              {result.model_used}, {result.inference_ms} ms
            </span>
          </div>

          {result.overall_note && <p className="mb-4 text-sm text-muted">{result.overall_note}</p>}

          <div className="grid gap-4 md:grid-cols-2">
            {Object.entries(result.translations || {}).map(([langKey, variant]) => {
              const meta = targetByKey[langKey];
              const dir = meta?.dir || "auto";
              const lang = meta?.lang || "und";
              const textVal = variant?.text || "";
              return (
                <article
                  key={langKey}
                  className="flex flex-col justify-between rounded-xl border border-line bg-white p-5"
                  style={{ borderTopWidth: "4px", borderTopColor: meta?.color || "#000" }}
                >
                  <div>
                    <div className="flex items-baseline justify-between gap-2">
                      <h3 className="font-medium">
                        {langKey}{" "}
                        {meta?.ar && meta.ar !== langKey && meta.ar !== "EN" && (
                          <span lang={lang} className="text-muted">
                            {meta.ar}
                          </span>
                        )}
                      </h3>
                      <span className="text-xs text-muted uppercase">{dir}</span>
                    </div>

                    <p
                      dir={dir}
                      lang={lang}
                      className={`mt-3 text-xl leading-relaxed ${dir === "rtl" ? "text-right" : "text-left"}`}
                    >
                      {textVal || "No translation returned."}
                    </p>

                    {variant?.note && <p className="mt-3 text-sm text-muted">{variant.note}</p>}
                  </div>

                  <div className="mt-4 flex flex-wrap items-start justify-between gap-2 border-t border-line pt-3">
                    <SpeakButton text={textVal} language={langKey} ttsBackend={ttsBackend} compact />
                    <button
                      type="button"
                      disabled={!textVal}
                      onClick={() => copy(langKey, textVal)}
                      className="rounded-full border border-line px-3 py-1 text-xs font-medium hover:border-ink disabled:opacity-40"
                    >
                      {copiedKey === langKey ? "Copied" : "Copy"}
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </section>
      )}
    </div>
  );
}
