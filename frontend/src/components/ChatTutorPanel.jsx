import { useCallback, useEffect, useRef, useState } from "react";
import { ApiError, sendChat } from "../api/client.js";
import { LANGUAGE_META, TRANSLATION_TARGETS, getDialectMeta } from "../dialects.js";
import OpenRouterBanner from "./OpenRouterBanner.jsx";
import SpeakButton from "./SpeakButton.jsx";

const MAX_HISTORY_TURNS = 16;

export default function ChatTutorPanel({ health }) {
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [targetLang, setTargetLang] = useState("English");
  const [replyMode, setReplyMode] = useState("auto");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);
  const endRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }, [messages, loading]);

  const send = useCallback(
    async (textOverride) => {
      const msg = (textOverride ?? input).trim();
      if (!msg || loading) return;
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;

      const historyPayload = messages
        .slice(-MAX_HISTORY_TURNS)
        .map((m) => ({ role: m.role, content: m.content.slice(0, 2000) }));

      const userEntry = { id: `u-${Date.now()}`, role: "user", content: msg };
      setMessages((prev) => [...prev, userEntry].slice(-MAX_HISTORY_TURNS));
      setInput("");
      setLoading(true);
      setError(null);

      try {
        const res = await sendChat(
          {
            message: msg,
            history: historyPayload,
            target_language: targetLang,
            reply_mode: replyMode,
            include_dialect_analysis: true,
            dialect_model: health?.models?.marbert ? "marbert" : "svm",
          },
          { signal: ctrl.signal }
        );
        setMessages((prev) =>
          [
            ...prev,
            {
              id: `a-${Date.now()}`,
              role: "assistant",
              content: res.reply,
              reply_language: res.reply_language,
              translation: res.translation,
              dialect_notes: res.dialect_notes,
              dialect_analysis: res.dialect_analysis,
              model_used: res.model_used,
              inference_ms: res.inference_ms,
            },
          ].slice(-MAX_HISTORY_TURNS)
        );
      } catch (e) {
        if (e.name === "AbortError") return;
        setError({
          message: e.message || "Chat request failed.",
          code: e instanceof ApiError ? e.code : "request_failed",
        });
      } finally {
        if (abortRef.current === ctrl) setLoading(false);
      }
    },
    [health, input, loading, messages, replyMode, targetLang]
  );

  const starters = [
    "شلون أگول 'where are you going' بالجنوبي والموصلي؟",
    "چۆن بە سۆرانی دەڵێن 'have a nice day'؟",
    "Explain the difference between شنو, ايش, and وش.",
  ];

  return (
    <div>
      <OpenRouterBanner configured={health?.openrouter_configured} feature="The Translating Chat Tutor" />

      <div className="rounded-2xl border-2 border-ink bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-3">
          <p className="font-medium">Iraqi Arabic, Kurdish, and English tutor</p>
          <div className="flex flex-wrap items-center gap-2 text-sm">
            <label className="flex items-center gap-1.5 text-muted">
              Reply in
              <select
                value={replyMode}
                onChange={(e) => setReplyMode(e.target.value)}
                className="rounded-full border border-line bg-paper px-2.5 py-1 text-xs text-ink focus:border-ink focus:outline-none"
              >
                <option value="auto">Auto</option>
                <option value="iraqi_arabic">Iraqi Arabic</option>
                <option value="kurdish_sorani">Sorani</option>
                <option value="kurdish_kurmanji">Kurmanji</option>
                <option value="english">English</option>
              </select>
            </label>
            <label className="flex items-center gap-1.5 text-muted">
              Translate to
              <select
                value={targetLang}
                onChange={(e) => setTargetLang(e.target.value)}
                className="rounded-full border border-line bg-paper px-2.5 py-1 text-xs text-ink focus:border-ink focus:outline-none"
              >
                {TRANSLATION_TARGETS.map((t) => (
                  <option key={t.key} value={t.key}>{t.short}</option>
                ))}
              </select>
            </label>
            {messages.length > 0 && (
              <button
                type="button"
                onClick={() => setMessages([])}
                className="rounded-full border border-line px-2.5 py-1 text-xs text-muted hover:border-ink hover:text-ink"
              >
                Clear
              </button>
            )}
          </div>
        </div>

        <div className="max-h-[28rem] min-h-[18rem] space-y-4 overflow-y-auto px-5 py-5">
          {messages.length === 0 && (
            <div className="space-y-4 py-4">
              <p className="text-sm text-muted">
                Ask how to phrase something across dialects, paste a sentence for feedback, or practice Kurdish and Iraqi Arabic with side-by-side translations. History stays capped at {MAX_HISTORY_TURNS} turns.
              </p>
              <div className="flex flex-wrap gap-2">
                {starters.map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => send(s)}
                    className="rounded-xl border border-line bg-paper px-3 py-2 text-left text-sm hover:border-ink"
                  >
                    <span dir="auto">{s}</span>
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) => {
            if (m.role === "user") {
              return (
                <div key={m.id} className="flex justify-end">
                  <div className="max-w-[85%] rounded-2xl bg-ink px-4 py-3 text-paper">
                    <p dir="auto" className="text-base leading-relaxed">{m.content}</p>
                  </div>
                </div>
              );
            }
            const langInfo = LANGUAGE_META[m.reply_language] || LANGUAGE_META.english;
            const dMeta = m.dialect_analysis ? getDialectMeta(m.dialect_analysis.predicted_dialect) : null;
            return (
              <div key={m.id} className="flex justify-start">
                <div className="max-w-[90%] rounded-2xl border border-line bg-paper px-4 py-3">
                  <p dir={langInfo.dir} lang={langInfo.lang} className={`text-base leading-relaxed ${langInfo.dir === "rtl" ? "text-right" : "text-left"}`}>
                    {m.content}
                  </p>
                  {m.translation && (
                    <div className="mt-2 border-t border-line pt-2">
                      <p className="text-[11px] font-medium text-muted">Translation ({targetLang})</p>
                      <p dir="auto" className="mt-0.5 text-sm text-ink">{m.translation}</p>
                    </div>
                  )}
                  {m.dialect_notes && (
                    <p className="mt-2 text-xs text-muted">{m.dialect_notes}</p>
                  )}
                  <div className="mt-3 flex flex-wrap items-center justify-between gap-2">
                    <SpeakButton
                      text={m.content}
                      language={m.reply_language}
                      bcp47={langInfo.bcp47}
                      ttsBackend={health?.tts_backend || "browser"}
                      label="Listen"
                      compact
                    />
                    <div className="flex flex-wrap items-center gap-2 text-[11px] text-muted">
                      {m.dialect_analysis && (
                        <span>
                          Your input:{" "}
                          <strong style={{ color: dMeta?.color || "#000" }}>
                            {m.dialect_analysis.detected_language === "iraqi_arabic"
                              ? `${m.dialect_analysis.predicted_dialect}`
                              : LANGUAGE_META[m.dialect_analysis.detected_language]?.label || m.dialect_analysis.detected_language}
                          </strong>
                          {m.dialect_analysis.mode === "heuristic_demo" ? " (demo)" : ""}
                        </span>
                      )}
                      <span>{m.inference_ms} ms</span>
                    </div>
                  </div>
                </div>
              </div>
            );
          })}

          {loading && (
            <div className="max-w-[70%] rounded-2xl border border-line bg-paper p-4" aria-busy="true">
              <div className="skeleton-line h-4 w-48 rounded" />
              <div className="skeleton-line mt-2 h-3 w-32 rounded" />
            </div>
          )}
          <div ref={endRef} />
        </div>

        <div className="border-t border-line p-4">
          {error && (
            <p role="alert" className="mb-3 rounded-lg border-l-4 border-red-700 bg-red-50 px-3 py-2 text-xs text-red-900">
              {error.message}
            </p>
          )}
          <div className="flex items-end gap-2">
            <textarea
              dir="auto"
              rows={2}
              maxLength={2000}
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
                  e.preventDefault();
                  send();
                }
              }}
              placeholder="Write in Iraqi Arabic, Sorani, Kurmanji, or English (Ctrl+Enter to send)…"
              className="flex-1 resize-none rounded-xl border border-line bg-paper px-3 py-2.5 text-sm leading-relaxed focus:border-ink focus:bg-white focus:outline-none"
            />
            <button
              type="button"
              onClick={() => send()}
              disabled={!input.trim() || loading}
              className="rounded-full bg-ink px-5 py-2.5 text-sm font-medium text-paper transition-opacity disabled:opacity-30"
            >
              Send
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
