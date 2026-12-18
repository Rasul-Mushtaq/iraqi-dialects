import { DIALECTS, LANGUAGE_META, MODEL_LABELS, MODEL_IDS, byKey, getDialectMeta, isDialectActive } from "../dialects.js";

function ModelToggle({ kind, tier, onChange, health, disabled }) {
  return (
    <div role="radiogroup" aria-label="Model" className="grid grid-cols-2 gap-1 rounded-xl bg-line/70 p-1">
      {["baseline", "transformer"].map((t) => {
        const trained = health?.models?.[MODEL_IDS[kind][t]];
        const active = tier === t;
        return (
          <button
            key={t}
            role="radio"
            aria-checked={active}
            disabled={disabled}
            onClick={() => onChange(t)}
            className={`rounded-lg px-3 py-2 text-left transition-colors ${active ? "bg-white shadow-[0_1px_0_#000]" : "hover:bg-white/50"}`}
          >
            <span className="block text-sm font-medium">{t === "baseline" ? "Classical baseline" : "Deep transformer"}</span>
            <span className="block text-xs text-muted">
              {MODEL_LABELS[kind][t]}
              {health?.models && !trained ? ", not trained" : ""}
            </span>
          </button>
        );
      })}
    </div>
  );
}

export default function ConfidenceChart({ result, kind, tier, onTierChange, loading, health, history }) {
  const winner = result ? getDialectMeta(result.predicted_dialect) : null;
  const langInfo = result?.detected_language ? LANGUAGE_META[result.detected_language] : null;
  const extraKeys = Object.keys(result?.probabilities ?? {}).filter((k) => !byKey[k]);
  const allDialects = [...DIALECTS, ...extraKeys.map((k) => getDialectMeta(k))];
  const isRowActive = (d) =>
    result?.probabilities ? Object.prototype.hasOwnProperty.call(result.probabilities, d.key) : isDialectActive(d.key, health);
  const activeRows = allDialects
    .filter(isRowActive)
    .map((d) => ({ ...d, active: true, p: result?.probabilities?.[d.key] ?? 0 }))
    .sort((a, b) => (result ? b.p - a.p : 0));
  const inactiveRows = allDialects.filter((d) => !isRowActive(d)).map((d) => ({ ...d, active: false, p: 0 }));
  const rows = [...activeRows, ...inactiveRows];
  const emptyShare = 1 / Math.max(1, activeRows.length);

  return (
    <aside className="lg:sticky lg:top-6 lg:self-start" aria-live="polite">
      <ModelToggle kind={kind} tier={tier} onChange={onTierChange} health={health} disabled={loading} />

      <div className={`mt-5 rounded-2xl border-2 border-ink bg-white p-6 transition-opacity ${loading ? "opacity-50" : ""}`}>
        {winner ? (
          <>
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="text-sm text-muted">{result.is_uncertain ? "Closest match (uncertain)" : "Most likely"}</p>
              {langInfo && (
                <span className="inline-flex items-center gap-1.5 rounded-full border border-line bg-paper px-2.5 py-0.5 text-xs font-medium">
                  <span className="h-2 w-2 rounded-full" style={{ background: langInfo.color }} />
                  {langInfo.label}
                </span>
              )}
            </div>
            <p lang="ar" dir="rtl" className="mt-1 text-right text-7xl font-bold leading-tight" style={{ color: winner.color }}>
              {winner.ar || winner.key}
            </p>
            <p className="text-xl font-medium">
              {winner.key} <span className="text-muted">{Math.round((result.probabilities[winner.key] ?? 0) * 100)}%</span>
            </p>
            {result.is_uncertain && (
              <p className="mt-3 rounded-lg border border-line bg-paper px-3 py-2 text-sm text-muted">
                {result.uncertainty_reason === "close_regions"
                  ? "Ambiguous or shared Iraqi phrasing: top regions are close."
                  : "Ambiguous or shared Iraqi phrasing: confidence across regions is low."}
              </p>
            )}
          </>
        ) : (
          <>
            <p className="text-xl font-medium">No prediction yet</p>
            <p className="mt-1 text-muted">
              Analyze a sentence or a voice clip to see how it splits across the {activeRows.length} verified regions.
            </p>
          </>
        )}

        <div className="mt-6 flex h-3 overflow-hidden rounded-full bg-line" aria-hidden="true">
          {activeRows.map((r) => (
            <div
              key={r.key}
              style={{ width: `${(result ? r.p : emptyShare) * 100}%`, background: result ? r.color : "transparent" }}
              className="transition-[width] duration-500"
            />
          ))}
        </div>

        <ul className="mt-5 space-y-3">
          {rows.map((r) => (
            <li key={r.key} className={r.active ? "" : "opacity-65"}>
              <div className="mb-1 flex items-baseline justify-between text-sm">
                <span className={r.key === winner?.key ? "font-medium" : ""}>
                  {r.key} <span lang="ar" className="text-muted">{r.ar}</span>
                </span>
                <span className={r.active ? "tabular-nums" : "text-xs text-muted"}>
                  {!r.active ? "Planned, no verified data" : result ? `${(r.p * 100).toFixed(1)}%` : "–"}
                </span>
              </div>
              <div className="h-2 rounded-full bg-line/70">
                {r.active && (
                  <div className="h-2 rounded-full transition-[width] duration-500" style={{ width: `${r.p * 100}%`, background: r.color }} />
                )}
              </div>
            </li>
          ))}
        </ul>

        {result && (
          <p className="mt-5 text-sm text-muted">
            Answered by <span className="font-medium text-ink">{result.model_used}</span> in {result.inference_ms} ms
          </p>
        )}
        {result?.mode === "heuristic_demo" && (
          <p className="mt-3 rounded-lg bg-amber-50 px-3 py-2 text-sm text-amber-900">
            Demo mode: no trained model was found, so these numbers come from a marker word list, not a classifier.
          </p>
        )}
        {result?.note && result.mode !== "heuristic_demo" && <p className="mt-3 text-sm text-muted">{result.note}</p>}
      </div>

      {history.length > 1 && (
        <div className="mt-6">
          <p className="mb-2 font-medium">Recent runs</p>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead className="text-left text-muted">
                <tr>
                  <th className="py-1 pr-3 font-normal">Model</th>
                  <th className="py-1 pr-3 font-normal">Input</th>
                  <th className="py-1 pr-3 font-normal">Prediction</th>
                  <th className="py-1 text-right font-normal">Time</th>
                </tr>
              </thead>
              <tbody>
                {history.map((h) => (
                  <tr key={h.at} className="border-t border-line">
                    <td className="py-1.5 pr-3">{h.model_used}</td>
                    <td className="max-w-[9rem] truncate py-1.5 pr-3" dir="auto">{h.input}</td>
                    <td className="py-1.5 pr-3">
                      <span className="mr-1.5 inline-block h-2 w-2 rounded-full" style={{ background: getDialectMeta(h.predicted_dialect).color }} />
                      {h.predicted_dialect} {Math.round((h.probabilities[h.predicted_dialect] ?? 0) * 100)}%
                    </td>
                    <td className="py-1.5 text-right tabular-nums">{h.inference_ms} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </aside>
  );
}
