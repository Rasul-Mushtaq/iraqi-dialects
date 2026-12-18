import { useEffect, useRef, useState } from "react";
import { gameTurn } from "../api/client.js";
import { byKey, getDialectMeta } from "../dialects.js";
import LanguageBadge from "./LanguageBadge.jsx";
import SpeakButton from "./SpeakButton.jsx";
import StatusBanner from "./StatusBanner.jsx";

const STARTER_CLUES = [
  "هسه دا اروح للشغل، لعد شوكت نلتقي؟",
  "چا يمه شبيك ضايج اليوم؟",
  "إيش قلتو؟ أنا رحتو للبيت وما لقيتو أحد.",
];

function DallahCharacter({ state = "listening", accent = "#1F4FA3" }) {
  const animClass =
    state === "thinking"
      ? "dallah-thinking"
      : state === "surprised"
        ? "dallah-surprised"
        : state === "celebrating"
          ? "dallah-celebrating"
          : "dallah-listening";

  return (
    <div className={`mx-auto w-36 h-36 flex items-center justify-center ${animClass}`} aria-label={`Dallah is ${state}`}>
      <svg viewBox="0 0 140 140" className="h-full w-full" role="img" aria-hidden="true">
        <circle cx="70" cy="70" r="62" fill="#FAFAF7" stroke={accent} strokeWidth="3" />
        <circle cx="70" cy="24" r="5" fill={accent} />
        <path d="M52 38 Q70 22 88 38 Z" fill="#000000" />
        <path d="M46 58 Q24 54 22 40 Q32 42 46 68 Z" fill="#000000" />
        <path d="M94 56 Q116 56 112 80 Q108 94 90 92" fill="none" stroke="#000000" strokeWidth="6" strokeLinecap="round" />
        <path d="M50 38 H90 L98 92 Q98 112 70 112 Q42 112 42 92 Z" fill="#FFFFFF" stroke="#000000" strokeWidth="3.5" />
        <rect x="44" y="84" width="52" height="8" rx="3" fill={accent} opacity="0.9" />
        {state === "surprised" ? (
          <>
            <circle cx="59" cy="60" r="5.5" fill="#000000" />
            <circle cx="81" cy="60" r="5.5" fill="#000000" />
            <circle cx="70" cy="74" r="4.5" fill="none" stroke="#000000" strokeWidth="2.5" />
          </>
        ) : state === "celebrating" ? (
          <>
            <path d="M53 60 Q59 53 65 60" fill="none" stroke="#000000" strokeWidth="3" strokeLinecap="round" />
            <path d="M75 60 Q81 53 87 60" fill="none" stroke="#000000" strokeWidth="3" strokeLinecap="round" />
            <path d="M58 72 Q70 83 82 72" fill="none" stroke={accent} strokeWidth="3" strokeLinecap="round" />
          </>
        ) : state === "guessing" ? (
          <>
            <circle cx="59" cy="60" r="3.5" fill="#000000" />
            <circle cx="81" cy="60" r="3.5" fill="#000000" />
            <path d="M54 52 L65 55" stroke="#000000" strokeWidth="2.5" strokeLinecap="round" />
            <path d="M75 55 L86 52" stroke="#000000" strokeWidth="2.5" strokeLinecap="round" />
            <path d="M60 73 Q70 78 80 73" fill="none" stroke="#000000" strokeWidth="2.5" strokeLinecap="round" />
          </>
        ) : (
          <>
            <circle cx="59" cy="60" r="3.5" fill="#000000" />
            <circle cx="81" cy="60" r="3.5" fill="#000000" />
            <path d="M61 73 H79" stroke="#000000" strokeWidth="2.5" strokeLinecap="round" />
          </>
        )}
        {state === "thinking" && (
          <>
            <circle cx="106" cy="28" r="3.5" fill={accent} className="dallah-thinking-dot" />
            <circle cx="116" cy="20" r="4.5" fill={accent} className="dallah-thinking-dot" style={{ animationDelay: "0.2s" }} />
          </>
        )}
      </svg>
    </div>
  );
}

const STATE_LABEL = {
  listening: "Listening for your first clue",
  thinking: "Weighing the regional markers",
  guessing: "Ready to guess",
  celebrating: "Locked in on the region",
  surprised: "Recalculating",
};

export default function GuesserGame({ health }) {
  const [clue, setClue] = useState("");
  const [round, setRound] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  const submitAction = async (action, overrideClue) => {
    const text = (overrideClue ?? clue).trim();
    if (action === "clue" && !text) return;
    if (loading) return;

    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    setError(null);

    const state =
      action === "reset" || !round
        ? { turn_number: 0, probabilities: {}, eliminated: [], clues: [] }
        : {
            turn_number: round.turn_number,
            probabilities: round.probabilities,
            eliminated: round.eliminated,
            clues: round.clues,
          };

    try {
      const res = await gameTurn(
        { action, text: action === "clue" ? text : null, model_type: "svm", state },
        { signal: ctrl.signal }
      );
      setRound(action === "reset" ? null : res);
      if (action === "clue" || action === "reset") setClue("");
    } catch (err) {
      if (err.name === "AbortError") return;
      setError(err);
    } finally {
      if (abortRef.current === ctrl) setLoading(false);
    }
  };

  const displayMood = loading ? "thinking" : round?.mood || "listening";
  const accent = round?.candidate ? getDialectMeta(round.candidate).color : "#1F4FA3";
  const ranked = round?.probabilities ? Object.entries(round.probabilities).sort((a, b) => b[1] - a[1]) : [];
  const ttsBackend = health?.tts_backend || "browser";

  return (
    <div className="grid gap-8 lg:grid-cols-[1fr_1.15fr]">
      <div className="rounded-2xl border-2 border-ink bg-white p-6 text-center space-y-4">
        <DallahCharacter state={displayMood} accent={accent} />

        <div>
          <p className="text-sm text-muted">Dallah, {STATE_LABEL[displayMood]}</p>
          {round?.candidate && (
            <p className="mt-1 text-3xl font-bold" style={{ color: accent }}>
              {round.candidate} ({Math.round((round.probabilities?.[round.candidate] ?? 0) * 100)}%)
            </p>
          )}
        </div>

        {round && (
          <div className="rounded-xl border border-line bg-paper px-4 py-3 text-left space-y-2">
            <p className="text-base leading-relaxed">{round.character_line}</p>
            {round.suggested_prompt && <p className="text-sm text-muted">{round.suggested_prompt}</p>}
            <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
              <SpeakButton text={round.character_line} language="English" ttsBackend={ttsBackend} compact />
              <span className="text-xs text-muted">
                Turn {round.turn_number} | {round.classifier_model_used} | {round.commentary_source}
              </span>
            </div>
            {round.commentary_note && <p className="text-xs text-muted">{round.commentary_note}</p>}
          </div>
        )}

        {round?.detected_language && (
          <div className="flex justify-center">
            <LanguageBadge code={round.detected_language} />
          </div>
        )}

        {ranked.length > 0 && (
          <div className="space-y-2.5 text-left pt-2">
            {ranked.map(([label, p]) => {
              const elim = round.eliminated?.includes(label);
              return (
                <div key={label} className={elim ? "opacity-45" : ""}>
                  <div className="mb-1 flex items-baseline justify-between text-sm">
                    <span className={label === round.candidate ? "font-medium" : ""}>
                      {label}
                      {elim ? " (eliminated)" : ""}
                    </span>
                    <span className="tabular-nums text-muted">{(p * 100).toFixed(1)}%</span>
                  </div>
                  <div className="h-2.5 rounded-full bg-line/70">
                    <div
                      className="h-2.5 rounded-full transition-[width] duration-500"
                      style={{ width: `${p * 100}%`, background: byKey[label]?.color || "#55534E" }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="space-y-5">
        <div className="rounded-2xl border-2 border-ink bg-white p-5 sm:p-6">
          <label htmlFor="game-clue" className="block font-medium">
            Give Dallah an Iraqi Arabic clue
          </label>
          <p className="mt-1 text-sm text-muted">
            Every turn updates probabilities using the real local classifier and top token attributions. OpenRouter powers character commentary when configured.
          </p>

          <textarea
            id="game-clue"
            dir="auto"
            rows={3}
            maxLength={1000}
            value={clue}
            onChange={(e) => setClue(e.target.value)}
            onKeyDown={(e) => (e.ctrlKey || e.metaKey) && e.key === "Enter" && clue.trim() && submitAction("clue")}
            placeholder="اكتب جملة باللهجة العراقية حتى تحزرها دلة..."
            className="mt-3 w-full resize-none rounded-lg border-2 border-ink bg-paper/40 px-4 py-3 text-xl leading-relaxed focus:outline-none focus-visible:ring-4 focus-visible:ring-lapis/30"
          />

          <div className="mt-3 flex flex-wrap items-center gap-2">
            <button
              type="button"
              disabled={!clue.trim() || loading || round?.status === "exhausted"}
              onClick={() => submitAction("clue")}
              className="rounded-full bg-ink px-5 py-2 font-medium text-paper disabled:opacity-30"
            >
              {loading ? "Thinking..." : "Send clue"}
            </button>
            <button
              type="button"
              disabled={!round || !round.can_lock_guess || loading}
              onClick={() => submitAction("lock_guess")}
              className="rounded-full border border-ink bg-white px-4 py-2 text-sm font-medium hover:bg-ink hover:text-paper transition-colors disabled:opacity-30"
            >
              Lock In Guess
            </button>
            <button
              type="button"
              disabled={!round || round.status !== "in_progress" || loading}
              onClick={() => submitAction("reject_guess")}
              className="rounded-full border border-line bg-white px-4 py-2 text-sm font-medium hover:border-ink disabled:opacity-30"
            >
              Wrong, Try Another Clue
            </button>
            <button
              type="button"
              onClick={() => submitAction("reset")}
              className="ml-auto rounded-full border border-line px-4 py-2 text-sm text-muted hover:border-ink hover:text-ink"
            >
              Reset Round
            </button>
          </div>

          <div className="mt-4 border-t border-line pt-4">
            <p className="mb-2 text-xs text-muted">Starter clues</p>
            <div className="flex flex-wrap gap-2">
              {STARTER_CLUES.map((s) => (
                <button
                  key={s}
                  type="button"
                  dir="rtl"
                  lang="ar"
                  disabled={loading}
                  onClick={() => {
                    setClue(s);
                    submitAction("clue", s);
                  }}
                  className="rounded-lg border border-line bg-paper px-3 py-1.5 text-sm hover:border-ink disabled:opacity-50"
                >
                  {s}
                </button>
              ))}
            </div>
          </div>

          <StatusBanner error={error} />
        </div>

        {round?.top_tokens?.length > 0 && (
          <div className="rounded-xl border border-line bg-white p-4">
            <p className="mb-2 text-sm font-medium">Top clue tokens (from local classifier)</p>
            <div lang="ar" dir="rtl" className="flex flex-wrap gap-2">
              {round.top_tokens.map((c, i) => (
                <span key={`${c.token}-${i}`} className="rounded border border-line bg-paper px-2.5 py-1 text-lg">
                  {c.token} <span className="text-xs text-muted tabular-nums">{c.weight.toFixed(2)}</span>
                </span>
              ))}
            </div>
          </div>
        )}

        {round?.clues?.length > 0 && (
          <div className="rounded-xl border border-line bg-white p-4">
            <p className="mb-2 text-sm font-medium">Clues this round</p>
            <ul className="space-y-1.5 text-sm max-h-48 overflow-y-auto">
              {round.clues.map((c, i) => (
                <li key={i} dir="auto" className="border-t border-line pt-1.5 first:border-t-0 first:pt-0">
                  <span className="text-muted mr-2">{i + 1}.</span>
                  {c}
                </li>
              ))}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}
