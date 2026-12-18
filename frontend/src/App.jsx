import { useCallback, useEffect, useRef, useState } from "react";
import TextAnalyzer from "./components/TextAnalyzer.jsx";
import AudioRecorder from "./components/AudioRecorder.jsx";
import ConfidenceChart from "./components/ConfidenceChart.jsx";
import DialectLexicon from "./components/DialectLexicon.jsx";
import { getHealth, predictAudio, predictText } from "./api/client.js";
import { DIALECTS, MODEL_IDS, isDialectActive } from "./dialects.js";

export default function App() {
  const [tab, setTab] = useState("text");
  const [tier, setTier] = useState("transformer");
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [health, setHealth] = useState(null);
  const lastRequest = useRef(null);

  useEffect(() => {
    getHealth().then(setHealth).catch(() => setHealth({ status: "offline" }));
  }, []);

  const run = useCallback(
    async (req, tierOverride) => {
      const t = tierOverride ?? tier;
      const modelType = MODEL_IDS[req.kind][t];
      setLoading(true);
      setError("");
      try {
        const res =
          req.kind === "text"
            ? await predictText(req.text, modelType)
            : await predictAudio(req.blob, req.filename, modelType, req.transcribe);
        lastRequest.current = req;
        const entry = { ...res, kind: req.kind, tier: t, requested: modelType, input: req.kind === "text" ? req.text : req.filename, at: Date.now() };
        setResult(entry);
        setHistory((h) => [entry, ...h].slice(0, 6));
      } catch (e) {
        setError(e.message || "The request failed. Check that the backend is running on port 8000.");
      } finally {
        setLoading(false);
      }
    },
    [tier]
  );

  // Switching model re-runs the last input so predictions and latency can be compared directly.
  const changeTier = (t) => {
    setTier(t);
    if (lastRequest.current?.kind === tab && !loading) run(lastRequest.current, t);
  };

  const insertMarker = (form) => {
    setTab("text");
    setText((prev) => (prev ? `${prev} ${form}` : form));
    document.getElementById("analyzer")?.scrollIntoView({ behavior: "smooth", block: "start" });
  };

  const tabResult = result?.kind === tab ? result : null;

  return (
    <div className="min-h-screen">
      <header className="mx-auto max-w-6xl px-5 pt-10 pb-8 sm:px-8 sm:pt-14">
        <div className="flex flex-wrap items-baseline justify-between gap-4">
          <p className="text-sm font-medium">Intra-Iraqi Dialect Identification</p>
          <HealthLine health={health} />
        </div>
        <h1 lang="ar" dir="rtl" className="mt-8 text-right text-6xl font-bold leading-[1.15] tracking-tight sm:text-8xl">
          من وين لهجتك؟
        </h1>
        <p className="mt-4 max-w-xl text-lg text-muted">
          Paste a sentence or record your voice. The models place it in one of Iraq&apos;s verified dialect regions and show which words or sounds gave it away.
        </p>
        <div className="mt-8 grid grid-cols-2 sm:grid-cols-4" aria-label="Dialect regions">
          {DIALECTS.map((d) => {
            const active = isDialectActive(d.key, health);
            return (
              <div key={d.key} className={`border-t-[6px] pt-2 pr-3 ${active ? "" : "opacity-60"}`} style={{ borderColor: d.color }}>
                <div className="flex items-baseline gap-2">
                  <span className="font-medium">{d.key}</span>
                  <span lang="ar" className="text-muted">{d.ar}</span>
                </div>
                <div className="text-sm text-muted">{d.region}</div>
                {!active && <div className="mt-0.5 text-xs text-muted">No training data yet</div>}
              </div>
            );
          })}
        </div>
      </header>

      <main id="analyzer" className="mx-auto grid max-w-6xl gap-10 px-5 pb-16 sm:px-8 lg:grid-cols-[1.1fr_1fr]">
        <section>
          <div role="tablist" className="mb-5 inline-flex rounded-full border border-ink p-1">
            {[
              ["text", "Text"],
              ["audio", "Voice"],
            ].map(([key, label]) => (
              <button
                key={key}
                role="tab"
                aria-selected={tab === key}
                onClick={() => setTab(key)}
                className={`rounded-full px-5 py-1.5 text-sm font-medium transition-colors ${tab === key ? "bg-ink text-paper" : "hover:bg-line"}`}
              >
                {label}
              </button>
            ))}
          </div>

          {tab === "text" ? (
            <TextAnalyzer value={text} onChange={setText} onAnalyze={(t) => run({ kind: "text", text: t })} loading={loading} result={tabResult} health={health} />
          ) : (
            <AudioRecorder
              onAnalyze={(blob, filename, transcribe) => run({ kind: "audio", blob, filename, transcribe })}
              loading={loading}
              result={tabResult}
            />
          )}

          {error && (
            <p role="alert" className="mt-4 border-l-4 border-red-700 bg-red-50 px-4 py-3 text-sm text-red-900">
              {error}
            </p>
          )}
        </section>

        <ConfidenceChart
          result={tabResult}
          kind={tab}
          tier={tier}
          onTierChange={changeTier}
          loading={loading}
          health={health}
          history={history.filter((h) => h.kind === tab)}
        />
      </main>

      <DialectLexicon onPick={insertMarker} />

      <footer className="mx-auto max-w-6xl px-5 py-10 text-sm text-muted sm:px-8">
        Research prototype. Dialect boundaries are gradual and speakers mix features, so treat every prediction as a probability, not a verdict.
      </footer>
    </div>
  );
}

function HealthLine({ health }) {
  if (!health) return <p className="text-sm text-muted">Checking backend…</p>;
  if (health.status === "offline")
    return <p className="text-sm text-red-800">Backend not reachable. Start it with uvicorn on port 8000.</p>;
  const trained = Object.entries(health.models).filter(([, v]) => v).map(([k]) => k);
  return (
    <p className="text-sm text-muted">
      {trained.length ? `Trained models: ${trained.join(", ")}` : "No trained models yet, running the heuristic demo"}
      {!health.ffmpeg && ". ffmpeg missing, so WebM recordings may fail"}
    </p>
  );
}
