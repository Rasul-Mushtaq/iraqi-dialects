import { useCallback, useEffect, useRef, useState } from "react";
import { sendGameTurn } from "../api/client.js";
import { alpha, getDialectMeta } from "../dialects.js";
import SpeakButton from "./SpeakButton.jsx";

function SleuthAvatar({ mood, accent }) {
  const animClass =
    mood === "thinking"
      ? "sleuth-thinking"
      : mood === "guessing" || mood === "celebrating"
        ? "sleuth-guessing"
        : "";

  const mouthPath =
    mood === "celebrating"
      ? "M44 68 Q60 80 76 68"
      : mood === "surprised"
        ? "M52 72 A8 6 0 1 0 68 72 A8 6 0 1 0 52 72"
        : mood === "guessing"
          ? "M47 70 Q60 75 73 67"
          : mood === "thinking"
            ? "M50 71 L70 69"
            : "M48 70 Q60 74 72 70";

  const leftBrow =
    mood === "surprised"
      ? "M36 42 Q44 35 52 41"
      : mood === "thinking"
        ? "M36 46 L52 44"
        : "M36 45 Q44 41 52 44";

  const rightBrow =
    mood === "surprised"
      ? "M68 41 Q76 35 84 42"
      : mood === "thinking"
        ? "M68 42 Q76 37 84 44"
        : "M68 44 Q76 41 84 45";

  return (
    <div className={`relative mx-auto flex h-32 w-32 items-center justify-center rounded-full border-2 border-ink bg-white ${animClass}`}>
      <svg viewBox="0 0 120 120" className="h-28 w-28" role="img" aria-label={`Dialect sleuth state: ${mood}`}>
        {/* Geometric Mesopotamian arch halo */}
        <path d="M18 96 Q60 8 102 96" fill="none" stroke={accent} strokeWidth="2.5" strokeDasharray="4 4" opacity="0.45" />
        {/* Head */}
        <circle cx="60" cy="58" r="30" fill="#FAFAF7" stroke="#000000" strokeWidth="2.5" />
        {/* Keffiyeh-inspired geometric headband line */}
        <path d="M31 46 Q60 32 89 46" fill="none" stroke={accent} strokeWidth="5" strokeLinecap="round" />
        {/* Brows */}
        <path d={leftBrow} fill="none" stroke="#000000" strokeWidth="2.2" strokeLinecap="round" />
        <path d={rightBrow} fill="none" stroke="#000000" strokeWidth="2.2" strokeLinecap="round" />
        {/* Eyes */}
        <circle cx="45" cy="54" r={mood === "surprised" ? 4.2 : 3.2} fill="#000000" />
        <circle cx="75" cy="54" r={mood === "surprised" ? 4.2 : 3.2} fill="#000000" />
        {/* Mouth */}
        <path d={mouthPath} fill="none" stroke="#000000" strokeWidth="2.4" strokeLinecap="round" />
        {/* Magnifier / signal badge when guessing or celebrating */}
        {(mood === "guessing" || mood === "thinking") && (
          <g transform="translate(80, 68)">
            <circle cx="10" cy="10" r="8" fill="#FAFAF7" stroke={accent} strokeWidth="2.5" />
            <line x1="16" y1="16" x2="23" y2="23" stroke="#000000" strokeWidth="2.5" strokeLinecap="round" />
          </g>
        )}
        {mood === "celebrating" && (
          <g stroke={accent} strokeWidth="2.5" strokeLinecap="round">
            <line x1="60" y1="10" x2="60" y2="20" />
            <line x1="25" y1="22" x2="32" y2="29" />
            <line x1="95" y1="22" x2="88" y2="29" />
          </g>
        )}
      </svg>
    </div>
  );
}

const INITIAL_GAME = {
  turn_number: 0,
  mood: "listening",
  status: "reset",
  candidate: null,
  probabilities: {},
  turn_probabilities: {},
  top_tokens: [],
  eliminated: [],
  clues: [],
  can_lock_guess: false,
  character_line: "Drop a natural Iraqi sentence and I will try to place your region.",
  suggested_prompt: "Try saying how you ask 'what?' or what you are doing right now.",
  classifier_model_used: "svm",
  classifier_mode: "trained",
  commentary_source: "local_fallback",
  commentary_note: null,
};

export default function DialectGuesserGame({ health }) {
  const [game, setGame] = useState(INITIAL_GAME);
  const [clue, setClue] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const abortRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const act = useCallback(
    async (action, textValue = "") => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      setLoading(true);
      setError("");
      try {
        const res = await sendGameTurn(
          {
            action,
            text: action === "clue" ? textValue : null,
            model_type: health?.models?.marbert ? "marbert" : "svm",
            state: {
              turn_number: game.turn_number,
              probabilities: game.probabilities,
              eliminated: game.eliminated,
              clues: game.clues,
            },
          },
          { signal: ctrl.signal }
        );
        setGame(res);
        if (action === "clue") setClue("");
      } catch (e) {
        if (e.name === "AbortError") return;
        setError(e.message || "Could not process game turn.");
      } finally {
        if (abortRef.current === ctrl) setLoading(false);
      }
    },
    [game.clues, game.eliminated, game.probabilities, game.turn_number, health]
  );

  const activeMeta = game.candidate ? getDialectMeta(game.candidate) : null;
  const accent = activeMeta?.color || "#1F4FA3";
  const rows = Object.entries(game.probabilities).sort((a, b) => b[1] - a[1]);

  return (
    <div className="grid gap-8 lg:grid-cols-[1.05fr_1fr]">
      <div className="rounded-2xl border-2 border-ink bg-white p-6">
        <div className="flex items-center justify-between gap-3">
          <p className="text-sm text-muted">
            Round turn <span className="font-medium text-ink tabular-nums">{game.turn_number}</span>
          </p>
          <span className="rounded-full border border-line bg-paper px-2.5 py-0.5 text-xs font-medium capitalize">
            {game.mood}
          </span>
        </div>

        <div className="mt-5">
          <SleuthAvatar mood={game.mood} accent={accent} />
        </div>

        <div className="mt-5 rounded-xl border border-line bg-paper p-4 text-center">
          <p className="text-base leading-relaxed text-ink">{game.character_line}</p>
          <p className="mt-2 text-xs text-muted">{game.suggested_prompt}</p>
          <div className="mt-3 flex justify-center">
            <SpeakButton
              text={game.character_line}
              language="English"
              bcp47="en-US"
              ttsBackend={health?.tts_backend || "browser"}
              label="Read line"
              compact
            />
          </div>
        </div>

        {game.commentary_note && (
          <p className="mt-3 text-center text-xs text-muted">{game.commentary_note}</p>
        )}

        <div className="mt-5">
          <label htmlFor="game-clue" className="mb-1.5 block text-sm font-medium">
            Give the next clue (Iraqi Arabic)
          </label>
          <textarea
            id="game-clue"
            dir="auto"
            rows={2}
            maxLength={1000}
            value={clue}
            disabled={loading || game.status === "guessed" || game.status === "exhausted"}
            onChange={(e) => setClue(e.target.value)}
            onKeyDown={(e) => {
              if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                e.preventDefault();
                if (clue.trim()) act("clue", clue.trim());
              }
            }}
            placeholder="مثلاً: شنو الأخبار؟ هسه دا أروح للبيت…"
            className="w-full resize-none rounded-lg border border-line bg-paper px-3 py-2.5 text-lg focus:border-ink focus:bg-white focus:outline-none disabled:opacity-50"
          />
          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button
              type="button"
              onClick={() => act("clue", clue.trim())}
              disabled={!clue.trim() || loading || game.status === "guessed" || game.status === "exhausted"}
              className="rounded-full bg-ink px-5 py-2 text-sm font-medium text-paper disabled:opacity-30"
            >
              {loading ? "Thinking…" : "Submit clue"}
            </button>
            {game.can_lock_guess && (
              <button
                type="button"
                onClick={() => act("lock_guess")}
                disabled={loading}
                className="rounded-full border border-ink px-4 py-2 text-sm font-medium text-ink hover:bg-ink hover:text-paper disabled:opacity-30"
                style={{ borderColor: accent }}
              >
                Lock In Guess: {game.candidate}
              </button>
            )}
            {game.status === "in_progress" && game.candidate && (
              <button
                type="button"
                onClick={() => act("reject_guess")}
                disabled={loading}
                className="rounded-full border border-line bg-white px-4 py-2 text-sm hover:border-ink disabled:opacity-30"
              >
                Wrong, Try Another Clue
              </button>
            )}
            <button
              type="button"
              onClick={() => {
                setClue("");
                act("reset");
              }}
              disabled={loading}
              className="ml-auto rounded-full border border-line px-3.5 py-2 text-xs text-muted hover:border-ink hover:text-ink"
            >
              Reset Round
            </button>
          </div>
          {error && (
            <p role="alert" className="mt-3 border-l-4 border-red-700 bg-red-50 px-3 py-2 text-xs text-red-900">
              {error}
            </p>
          )}
        </div>
      </div>

      <aside className="space-y-4">
        <div className="rounded-2xl border border-line bg-white p-5">
          <div className="flex items-baseline justify-between gap-2">
            <h3 className="font-medium">Live region probabilities</h3>
            <span className="text-xs text-muted">
              {game.classifier_model_used} ({game.classifier_mode})
            </span>
          </div>
          {rows.length > 0 ? (
            <ul className="mt-4 space-y-3">
              {rows.map(([lab, p]) => {
                const meta = getDialectMeta(lab);
                const elim = game.eliminated.includes(lab);
                return (
                  <li key={lab} className={elim ? "opacity-40 line-through" : ""}>
                    <div className="mb-1 flex items-baseline justify-between text-sm">
                      <span>
                        {lab} <span lang="ar" className="text-muted">{meta.ar}</span>
                      </span>
                      <span className="tabular-nums">{(p * 100).toFixed(1)}%</span>
                    </div>
                    <div className="h-2 rounded-full bg-line/70">
                      <div className="h-2 rounded-full transition-[width] duration-500" style={{ width: `${p * 100}%`, background: meta.color }} />
                    </div>
                  </li>
                );
              })}
            </ul>
          ) : (
            <p className="mt-3 text-sm text-muted">
              Submit your first clue to compute pooled probabilities from the real text classifier.
            </p>
          )}
        </div>

        {game.top_tokens.length > 0 && (
          <div className="rounded-2xl border border-line bg-white p-5">
            <h3 className="font-medium">Latest clue weights</h3>
            <div dir="rtl" lang="ar" className="mt-3 flex flex-wrap gap-2 text-lg">
              {game.top_tokens.map((t, i) => (
                <span
                  key={`${t.token}-${i}`}
                  title={`weight ${t.weight.toFixed(2)}`}
                  className="rounded px-2 py-0.5"
                  style={{
                    background: t.weight > 0.02 ? alpha(accent, 0.14 + t.weight * 0.72) : "#F1EFE9",
                    color: t.weight > 0.55 ? "#fff" : "#000",
                  }}
                >
                  {t.token}
                </span>
              ))}
            </div>
          </div>
        )}

        {game.clues.length > 0 && (
          <div className="rounded-2xl border border-line bg-white p-5">
            <h3 className="font-medium">Clues this round</h3>
            <ol className="mt-2 list-decimal space-y-1.5 pl-5 text-sm text-muted">
              {game.clues.map((c, idx) => (
                <li key={idx} dir="auto" className="text-ink">{c}</li>
              ))}
            </ol>
          </div>
        )}
      </aside>
    </div>
  );
}
