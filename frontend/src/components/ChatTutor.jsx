import { useEffect, useRef, useState } from "react";
import { chatTutor } from "../api/client.js";
import { LANGUAGE_META, TRANSLATION_TARGETS, byKey, targetByKey } from "../dialects.js";
import LanguageBadge from "./LanguageBadge.jsx";
import OpenRouterBanner from "./OpenRouterBanner.jsx";
import SpeakButton from "./SpeakButton.jsx";
import StatusBanner from "./StatusBanner.jsx";

const MAX_HISTORY_TURNS = 16;

const REPLY_MODES = [
  ["auto", "Auto-match user"],
  ["iraqi_arabic", "Iraqi Arabic"],
  ["kurdish_sorani", "Kurdish (Sorani)"],
  ["kurdish_kurmanji", "Kurdish (Kurmanji)"],
  ["english", "English"],
];

export default function ChatTutor({ health }) {
  const [messages, setMessages] = useState([]);
  const [draft, setDraft] = useState("");
  const [replyMode, setReplyMode] = useState("auto");
  const [targetLanguage, setTargetLanguage] = useState("English");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const abortRef = useRef(null);
  const endRef = useRef(null);

  useEffect(() => () => abortRef.current?.abort(), []);
  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [messages.length, loading]);

  const send = async (overrideText) => {
    const content = (overrideText ?? draft).trim();
    if (!content || loading) return;
    setDraft("");
    setError(null);
    const history = messages
      .slice(-MAX_HISTORY_TURNS)
      .map((m) => ({ role: m.role, content: m.content }));
    const userMsg = { id: `u-${Date.now()}`, role: "user", content };
    setMessages((prev) => [...prev.slice(-(MAX_HISTORY_TURNS + 3)), userMsg]);

    abortRef.current?.abort();
    const ctrl = new AbortController();
    abortRef.current = ctrl;
    setLoading(true);
    try {
      const res = await chatTutor(
        {
          message: content,
          history,
          target_language: targetLanguage,
          reply_mode: replyMode,
          include_dialect_analysis: true,
          dialect_model: "svm",
        },
        { signal: ctrl.signal }
      );
      setMessages((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          content: res.reply,
          replyLanguage: res.reply_language,
          translation: res.translation,
          translationTarget: targetLanguage,
          dialectNotes: res.dialect_notes,
          dialectAnalysis: res.dialect_analysis,
          modelUsed: res.model_used,
          inferenceMs: res.inference_ms,
        },
      ]);
    } catch (err) {
      if (err.name === "AbortError") return;
      setError(err);
      setMessages((prev) => prev.filter((m) => m.id !== userMsg.id));
      setDraft(content);
    } finally {
      if (abortRef.current === ctrl) setLoading(false);
    }
  };

  const resetChat = () => {
    abortRef.current?.abort();
    setMessages([]);
    setError(null);
    setLoading(false);
  };

  const ttsBackend = health?.tts_backend || "browser";

  return (
    <div className="space-y-4">
      <OpenRouterBanner configured={health?.openrouter_configured} feature="Chat Tutor" />

      <div className="rounded-2xl border-2 border-ink bg-white flex flex-col">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-3.5">
          <div className="flex flex-wrap items-center gap-3 text-sm">
            <label className="flex items-center gap-2">
              <span className="text-muted">Reply in</span>
              <select
                value={replyMode}
                onChange={(e) => setReplyMode(e.target.value)}
                className="rounded-lg border border-line bg-paper px-2.5 py-1 text-sm focus:border-ink focus:outline-none"
              >
                {REPLY_MODES.map(([val, lab]) => (
                  <option key={val} value={val}>
                    {lab}
                  </option>
                ))}
              </select>
            </label>
            <label className="flex items-center gap-2">
              <span className="text-muted">Translate to</span>
              <select
                value={targetLanguage}
                onChange={(e) => setTargetLanguage(e.target.value)}
                className="rounded-lg border border-line bg-paper px-2.5 py-1 text-sm focus:border-ink focus:outline-none"
              >
                {TRANSLATION_TARGETS.map((t) => (
                  <option key={t.key} value={t.key}>
                    {t.key}
                  </option>
                ))}
              </select>
            </label>
          </div>

          <button
            type="button"
            onClick={resetChat}
            disabled={!messages.length && !loading}
            className="rounded-full border border-line px-3 py-1 text-xs font-medium hover:border-ink disabled:opacity-40"
          >
            Clear chat
          </button>
        </div>

        <div className="flex-1 space-y-4 overflow-y-auto px-5 py-5 max-h-[520px] min-h-[300px]" aria-live="polite">
          {messages.length === 0 && (
            <div className="py-8 text-center">
              <p className="text-lg font-medium">Practice Iraqi Arabic, Kurdish, or English</p>
              <p className="mt-1 text-sm text-muted">
                Each reply includes a translation, dialect notes, and real local classifier analysis on your message.
              </p>
              <div className="mt-5 flex flex-wrap justify-center gap-2">
                {[
                  "شلونك عيني؟ شلون اقول صباح الخير بالبصراوي؟",
                  "سڵاو، چۆن دەتوانم بڵێم سوپاس بە عێراقی؟",
                  "How do I tell Baghdadi apart from Moslawi in one sentence?",
                ].map((s) => (
                  <button
                    key={s}
                    type="button"
                    onClick={() => send(s)}
                    className="rounded-lg border border-line bg-paper px-3 py-2 text-sm hover:border-ink"
                  >
                    {s}
                  </button>
                ))}
              </div>
            </div>
          )}

          {messages.map((m) => {
            if (m.role === "user") {
              return (
                <div key={m.id} className="flex justify-end">
                  <div dir="auto" className="max-w-[85%] rounded-2xl rounded-br-sm bg-ink px-4 py-3 text-paper">
                    {m.content}
                  </div>
                </div>
              );
            }
            const rMeta = LANGUAGE_META[String(m.replyLanguage || "").toLowerCase()] || LANGUAGE_META.unknown;
            const tMeta = targetByKey[m.translationTarget];
            return (
              <div key={m.id} className="flex justify-start">
                <article className="max-w-[92%] rounded-2xl rounded-bl-sm border border-line bg-paper/70 px-4 py-3.5 space-y-2.5">
                  <div className="flex flex-wrap items-center gap-2 text-xs text-muted">
                    <span className="font-medium text-ink">{rMeta.label}</span>
                    {m.dialectAnalysis?.detected_language && <LanguageBadge code={m.dialectAnalysis.detected_language} />}
                    {m.dialectAnalysis?.predicted_dialect && (
                      <span className="inline-flex items-center gap-1">
                        <span
                          className="h-2 w-2 rounded-full"
                          style={{ background: byKey[m.dialectAnalysis.predicted_dialect]?.color || "#55534E" }}
                        />
                        {m.dialectAnalysis.predicted_dialect}
                      </span>
                    )}
                  </div>

                  <p
                    dir={rMeta.dir}
                    lang={rMeta.lang}
                    className={`text-lg leading-relaxed ${rMeta.dir === "rtl" ? "text-right" : "text-left"}`}
                  >
                    {m.content}
                  </p>

                  {m.translation && (
                    <p
                      dir={tMeta?.dir || "auto"}
                      lang={tMeta?.lang || "und"}
                      className={`border-t border-line pt-2 text-sm text-muted ${tMeta?.dir === "rtl" ? "text-right" : "text-left"}`}
                    >
                      <span className="font-medium text-ink">{m.translationTarget}: </span>
                      {m.translation}
                    </p>
                  )}

                  {m.dialectNotes && <p className="text-xs text-muted">{m.dialectNotes}</p>}

                  <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
                    <SpeakButton text={m.content} language={m.replyLanguage} ttsBackend={ttsBackend} compact />
                    <span className="text-[11px] text-muted tabular-nums">
                      {m.modelUsed}, {m.inferenceMs} ms
                    </span>
                  </div>
                </article>
              </div>
            );
          })}

          {loading && (
            <div className="flex justify-start">
              <div className="rounded-2xl border border-line bg-paper px-4 py-3 text-sm text-muted animate-pulse">
                Thinking and translating...
              </div>
            </div>
          )}
          <div ref={endRef} />
        </div>

        <div className="border-t border-line px-5 py-4">
          <StatusBanner error={error} onRetry={draft.trim() ? () => send() : undefined} />
          <div className="mt-2 flex flex-col gap-3 sm:flex-row sm:items-end">
            <textarea
              dir="auto"
              rows={2}
              maxLength={2000}
              value={draft}
              onChange={(e) => setDraft(e.target.value)}
              onKeyDown={(e) => (e.ctrlKey || e.metaKey) && e.key === "Enter" && send()}
              placeholder="Message the tutor in Iraqi Arabic, Kurdish, or English..."
              className="flex-1 resize-none rounded-xl border-2 border-ink bg-white px-3.5 py-2.5 text-base focus:outline-none focus-visible:ring-4 focus-visible:ring-lapis/30"
            />
            <button
              type="button"
              onClick={() => send()}
              disabled={!draft.trim() || loading}
              className="rounded-full bg-ink px-6 py-2.5 font-medium text-paper transition-opacity disabled:opacity-30"
            >
              Send
            </button>
          </div>
          <p className="mt-2 text-xs text-muted">
            History is capped at {MAX_HISTORY_TURNS} turns in client state and validated server-side. Ctrl+Enter to send.
          </p>
        </div>
      </div>
    </div>
  );
}
