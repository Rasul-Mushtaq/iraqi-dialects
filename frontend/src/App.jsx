import { useCallback, useEffect, useRef, useState } from "react";
import TextAnalyzer from "./components/TextAnalyzer.jsx";
import AudioRecorder from "./components/AudioRecorder.jsx";
import ConfidenceChart from "./components/ConfidenceChart.jsx";
import DialectLexicon from "./components/DialectLexicon.jsx";
import SoleTranslator from "./components/SoleTranslator.jsx";
import VoiceTranslator from "./components/VoiceTranslator.jsx";
import ChatTutor from "./components/ChatTutor.jsx";
import GuesserGame from "./components/GuesserGame.jsx";
import StatusBanner from "./components/StatusBanner.jsx";
import { getHealth, predictAudio, predictText } from "./api/client.js";
import { DIALECTS, MODEL_IDS, isDialectActive } from "./dialects.js";

const WORKSPACES = [
  { id: "identifier", label: "Identifier", shortcut: "1" },
  { id: "translator", label: "Translator", shortcut: "2" },
  { id: "voice", label: "Voice Translate", shortcut: "3" },
  { id: "chat", label: "Chat Tutor", shortcut: "4" },
  { id: "game", label: "Guesser Game", shortcut: "5" },
];

export default function App() {
  const [workspace, setWorkspace] = useState("identifier");
  const [tab, setTab] = useState("text");
  const [tier, setTier] = useState("transformer");
  const [text, setText] = useState("");
  const [result, setResult] = useState(null);
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [health, setHealth] = useState(null);
  const [lexiconOpen, setLexiconOpen] = useState(false);
  const lastRequest = useRef(null);
  const abortRef = useRef(null);

  useEffect(() => {
    const ctrl = new AbortController();
    getHealth({ signal: ctrl.signal })
      .then(setHealth)
      .catch(() => setHealth({ status: "offline" }));
    return () => ctrl.abort();
  }, []);

  useEffect(() => {
    const onKeyDown = (e) => {
      if (e.key === "Escape") {
        setLexiconOpen(false);
        if (typeof window !== "undefined" && "speechSynthesis" in window) {
          window.speechSynthesis.cancel();
        }
        return;
      }
      const tag = e.target?.tagName?.toLowerCase();
      if (tag === "input" || tag === "textarea" || tag === "select" || e.target?.isContentEditable) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;
      const hit = WORKSPACES.find((w) => w.shortcut === e.key);
      if (hit) setWorkspace(hit.id);
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    abortRef.current?.abort();
  }, [workspace, tab]);

  const run = useCallback(
    async (req, tierOverride) => {
      const t = tierOverride ?? tier;
      const modelType = MODEL_IDS[req.kind][t];
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setLoading(true);
      setError(null);
      try {
        const res =
          req.kind === "text"
            ? await predictText(req.text, modelType, { signal: ctrl.signal })
            : await predictAudio(req.blob, req.filename, modelType, req.transcribe, { signal: ctrl.signal });
        lastRequest.current = req;
        const entry = {
          ...res,
          kind: req.kind,
          tier: t,
          requested: modelType,
          input: req.kind === "text" ? req.text : req.filename,
          at: Date.now(),
        };
        setResult(entry);
        setHistory((h) => [entry, ...h].slice(0, 6));
      } catch (err) {
        if (err.name === "AbortError") return;
        setError(err);
      } finally {
        if (abortRef.current === ctrl) setLoading(false);
      }
    },
    [tier]
  );

  const changeTier = (t) => {
    setTier(t);
    if (lastRequest.current?.kind === tab && !loading) run(lastRequest.current, t);
  };

  const insertMarker = (form) => {
    setWorkspace("identifier");
    setTab("text");
    setLexiconOpen(false);
    setText((prev) => (prev ? `${prev} ${form}` : form));
    setTimeout(() => {
      document.getElementById("main-workspace")?.scrollIntoView({ behavior: "smooth", block: "start" });
    }, 50);
  };

  const tabResult = result?.kind === tab ? result : null;

  return (
    <div className="min-h-screen flex flex-col">
      <div className="border-b border-line bg-paper/95 backdrop-blur sticky top-0 z-30">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 px-5 py-3 sm:px-8">
          <button type="button" onClick={() => setWorkspace("identifier")} className="flex items-center gap-2.5 text-left">
            <img src="/favicon.svg" alt="" className="h-7 w-7" />
            <span className="font-bold tracking-tight">Iraqi Language &amp; Dialect Hub</span>
          </button>

          <div className="flex flex-wrap items-center gap-2">
            <HealthLine health={health} />
            <button
              type="button"
              onClick={() => setLexiconOpen((v) => !v)}
              aria-expanded={lexiconOpen}
              className={`rounded-full border px-3.5 py-1 text-sm font-medium transition-colors ${
                lexiconOpen ? "border-ink bg-ink text-paper" : "border-line bg-white hover:border-ink"
              }`}
            >
              Lexicon
            </button>
          </div>
        </div>

        <nav aria-label="Workspaces" className="mx-auto flex max-w-6xl gap-1 overflow-x-auto px-5 pb-2.5 sm:px-8">
          {WORKSPACES.map((w) => {
            const active = workspace === w.id;
            return (
              <button
                key={w.id}
                type="button"
                aria-current={active ? "page" : undefined}
                onClick={() => setWorkspace(w.id)}
                className={`shrink-0 rounded-full px-4 py-1.5 text-sm font-medium transition-colors ${
                  active ? "bg-ink text-paper" : "text-muted hover:bg-line/70 hover:text-ink"
                }`}
              >
                {w.label}
              </button>
            );
          })}
        </nav>
      </div>

      <header className="mx-auto w-full max-w-6xl px-5 pt-8 pb-6 sm:px-8 sm:pt-10">
        <div className="grid gap-6 lg:grid-cols-[1.2fr_1fr] lg:items-end">
          <div>
            <h1 lang="ar" dir="rtl" className="text-right text-5xl font-bold leading-[1.15] tracking-tight sm:text-7xl lg:text-left lg:text-6xl">
              من وين لهجتك؟
            </h1>
            <p className="mt-3 max-w-2xl text-base text-muted sm:text-lg">
              Identify Iraqi Arabic dialects with local classifiers, and translate, converse, or play across Iraqi Arabic, Kurdish (Sorani and Kurmanji), and English via OpenRouter.
            </p>
          </div>
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-2 xl:grid-cols-4" aria-label="Dialect regions">
            {DIALECTS.map((d) => {
              const active = isDialectActive(d.key, health);
              return (
                <div key={d.key} className={`border-t-[5px] pt-2 pr-2 ${active ? "" : "opacity-65"}`} style={{ borderColor: d.color }}>
                  <div className="flex items-baseline gap-1.5">
                    <span className="text-sm font-medium">{d.key}</span>
                    <span lang="ar" className="text-xs text-muted">{d.ar}</span>
                  </div>
                  <div className="text-xs text-muted">{active ? "Verified class" : "Planned"}</div>
                </div>
              );
            })}
          </div>
        </div>
      </header>

      <main id="main-workspace" className="mx-auto w-full max-w-6xl flex-1 px-5 pb-14 sm:px-8">
        {workspace === "identifier" && (
          <div className="grid gap-10 lg:grid-cols-[1.1fr_1fr]">
            <section>
              <div role="tablist" className="mb-5 inline-flex rounded-full border border-ink p-1">
                {[
                  ["text", "Text"],
                  ["audio", "Voice"],
                ].map(([key, label]) => (
                  <button
                    key={key}
                    type="button"
                    role="tab"
                    aria-selected={tab === key}
                    onClick={() => setTab(key)}
                    className={`rounded-full px-5 py-1.5 text-sm font-medium transition-colors ${
                      tab === key ? "bg-ink text-paper" : "hover:bg-line"
                    }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {tab === "text" ? (
                <TextAnalyzer
                  value={text}
                  onChange={setText}
                  onAnalyze={(t) => run({ kind: "text", text: t })}
                  loading={loading}
                  result={tabResult}
                  health={health}
                />
              ) : (
                <AudioRecorder
                  onAnalyze={(blob, filename, transcribe) => run({ kind: "audio", blob, filename, transcribe })}
                  loading={loading}
                  result={tabResult}
                />
              )}

              <StatusBanner error={error} onRetry={lastRequest.current ? () => run(lastRequest.current) : undefined} />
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
          </div>
        )}

        {workspace === "translator" && <SoleTranslator health={health} />}
        {workspace === "voice" && <VoiceTranslator health={health} />}
        {workspace === "chat" && <ChatTutor health={health} />}
        {workspace === "game" && <GuesserGame health={health} />}
      </main>

      {lexiconOpen && (
        <div
          className="fixed inset-0 z-50 flex justify-end bg-ink/35"
          role="dialog"
          aria-modal="true"
          aria-label="Dialect markers lexicon"
          onClick={(e) => {
            if (e.target === e.currentTarget) setLexiconOpen(false);
          }}
        >
          <div className="relative h-full w-full max-w-4xl overflow-y-auto bg-paper px-6 py-6 shadow-xl">
            <div className="mb-4 flex justify-end">
              <button
                type="button"
                onClick={() => setLexiconOpen(false)}
                className="rounded-full border border-ink bg-white px-4 py-1.5 text-sm font-medium hover:bg-ink hover:text-paper"
              >
                Close (Esc)
              </button>
            </div>
            <DialectLexicon onPick={insertMarker} health={health} embedded />
          </div>
        </div>
      )}

      <DialectLexicon onPick={insertMarker} health={health} />

      <footer className="mx-auto w-full max-w-6xl px-5 py-8 text-sm text-muted sm:px-8">
        Research prototype. Dialect boundaries are gradual and speakers mix features, so treat every prediction as a probability, not a verdict. Shortcuts: 1 to 5 switch workspaces, Ctrl+Enter submits, Esc closes overlays and stops speech.
      </footer>
    </div>
  );
}

function HealthLine({ health }) {
  if (!health) return <p className="text-xs text-muted">Checking backend...</p>;
  if (health.status === "offline") {
    return <p className="text-xs text-red-800">Backend offline (start uvicorn on port 8000)</p>;
  }
  const trained = Object.entries(health.models || {}).filter(([, v]) => v).map(([k]) => k);
  return (
    <p className="text-xs text-muted">
      {trained.length ? `Models: ${trained.join(", ")}` : "Heuristic demo"}
      {` | OpenRouter: ${health.openrouter_configured ? "ready" : "key missing"}`}
      {!health.ffmpeg ? " | ffmpeg missing" : ""}
    </p>
  );
}
