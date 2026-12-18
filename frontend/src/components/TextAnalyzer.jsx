import { LANGUAGE_META, SAMPLES, alpha, byKey, isDialectActive } from "../dialects.js";
import LanguageBadge from "./LanguageBadge.jsx";
import SpeakButton from "./SpeakButton.jsx";

export default function TextAnalyzer({ value, onChange, onAnalyze, loading, result, health }) {
  const attrs = result?.token_attributions ?? null;
  const color = result ? byKey[result.predicted_dialect]?.color ?? "#000" : "#000";
  const canSubmit = value.trim().length > 0 && !loading;
  const samples = SAMPLES.filter((s) => isDialectActive(s.label, health));
  const detLang = result?.detected_language ?? null;
  const isNonIraqi = detLang && detLang !== "iraqi_arabic" && detLang !== "unknown";

  const submit = () => canSubmit && onAnalyze(value.trim());

  return (
    <div>
      <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
        <label htmlFor="dialect-text" className="font-medium">
          Sentence in Iraqi Arabic (or Kurdish / English to pre-check)
        </label>
        {detLang && <LanguageBadge code={detLang} />}
      </div>

      <textarea
        id="dialect-text"
        dir="auto"
        lang="ar"
        rows={5}
        maxLength={5000}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        onKeyDown={(e) => (e.ctrlKey || e.metaKey) && e.key === "Enter" && submit()}
        placeholder="اكتب جملة باللهجة العراقية..."
        className="w-full resize-y rounded-lg border-2 border-ink bg-white px-4 py-3 text-xl leading-loose placeholder:text-muted/60 focus:outline-none focus-visible:ring-4 focus-visible:ring-lapis/30"
      />
      <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
        <span className="text-sm text-muted">{value.length} / 5000, Ctrl+Enter to analyze</span>
        <div className="flex items-center gap-2">
          {value.trim() && (
            <SpeakButton
              text={value.trim()}
              language={detLang || "iraqi_arabic"}
              ttsBackend={health?.tts_backend || "browser"}
              compact
            />
          )}
          <button
            type="button"
            onClick={submit}
            disabled={!canSubmit}
            className="rounded-full bg-ink px-6 py-2.5 font-medium text-paper transition-opacity disabled:opacity-30"
          >
            {loading ? "Analyzing..." : "Analyze text"}
          </button>
        </div>
      </div>

      {isNonIraqi && (
        <p className="mt-4 border-l-4 border-ochre bg-amber-50/70 px-4 py-2.5 text-sm text-ink">
          Language pre-check detected <strong>{LANGUAGE_META[detLang]?.label || detLang}</strong>. Regional dialect scores
          below come from the Iraqi Arabic classifier and should be treated as out-of-domain. Use the Translator workspace
          for Kurdish or English.
        </p>
      )}

      <div className="mt-6">
        <p className="mb-2 text-sm text-muted">Try a sample</p>
        <div className="grid gap-2 sm:grid-cols-3">
          {samples.map((s) => (
            <button
              key={s.city}
              type="button"
              onClick={() => {
                onChange(s.text);
                onAnalyze(s.text);
              }}
              disabled={loading}
              className="group rounded-lg border border-line bg-white px-3 py-2 text-left transition-colors hover:border-ink disabled:opacity-50"
            >
              <span className="flex items-center gap-2 text-sm font-medium">
                <span className="h-2.5 w-2.5 rounded-full" style={{ background: byKey[s.label]?.color ?? "#000" }} />
                {s.city}
              </span>
              <span lang="ar" dir="rtl" className="mt-1 block truncate text-right text-muted">
                {s.text}
              </span>
            </button>
          ))}
        </div>
      </div>

      {attrs && attrs.length > 0 && (
        <div className="mt-8">
          <p className="mb-1 font-medium">Why {result.predicted_dialect}</p>
          <p className="mb-3 text-sm text-muted">Darker words pushed the model harder toward this region.</p>
          <div lang="ar" dir="rtl" className="flex flex-wrap gap-x-1.5 gap-y-2 rounded-lg border border-line bg-white p-4 text-2xl leading-relaxed">
            {attrs.map((a, i) => (
              <span
                key={`${a.token}-${i}`}
                title={`weight ${a.weight.toFixed(2)}`}
                className="rounded px-1.5"
                style={{
                  background: a.weight > 0.02 ? alpha(color, 0.12 + a.weight * 0.78) : "transparent",
                  color: a.weight > 0.55 ? "#fff" : "#000",
                }}
              >
                {a.token}
              </span>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
