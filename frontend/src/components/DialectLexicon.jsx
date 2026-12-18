import { useMemo, useState } from "react";
import { DIALECTS, PLANNED_REGIONS, byKey, isDialectActive } from "../dialects.js";

const SHARED = { key: "Shared", ar: "مشترك", color: "#55534E" };

// Illustrative markers, not an exhaustive dialectology. Many features overlap across regions.
const ENTRIES = [
  { form: "شنو", gloss: "what?", region: "Baghdadi", type: "Lexical", note: "Core Baghdadi question word. Mosul says ايش, Anbar says وش." },
  { form: "هسه", gloss: "now", region: "Baghdadi", type: "Lexical", note: "Often stretched in writing (هسهههه); the normaliser keeps it as هسهه." },
  { form: "دا اروح", gloss: "I'm going", region: "Baghdadi", type: "Grammar", note: "Progressive particle دا before the verb." },
  { form: "يمعود", gloss: "come on, man", region: "Baghdadi", type: "Lexical", note: "" },
  { form: "لعد", gloss: "then, so", region: "Baghdadi", type: "Lexical", note: "" },
  { form: "چا", gloss: "so, then (discourse particle)", region: "Southern", type: "Lexical", note: "Very frequent in Basra and Nasiriyah speech." },
  { form: "يمه", gloss: "mum; also an exclamation", region: "Southern", type: "Lexical", note: "" },
  { form: "هلبت", gloss: "perhaps", region: "Southern", type: "Lexical", note: "" },
  { form: "شنهو", gloss: "what?", region: "Southern", type: "Lexical", note: "" },
  { form: "ك ← چ", gloss: "/k/ said as [tʃ], as in چلب 'dog'", region: "Southern", type: "Sound", note: "Found across gelet Iraqi, most widespread in the south. Wav2Vec2 can hear it even when spelling hides it." },
  { form: "قلتو", gloss: "I said", region: "Northern", type: "Grammar", note: "First-person ending -tu. It gives the qeltu dialect group its name." },
  { form: "رحتو", gloss: "I went", region: "Northern", type: "Grammar", note: "Same -tu ending; Baghdad says رحت." },
  { form: "ايش", gloss: "what?", region: "Northern", type: "Lexical", note: "" },
  { form: "ق", gloss: "/q/ kept as [q], as in قال 'he said'", region: "Northern", type: "Sound", note: "Gelet dialects say گال instead." },
  { form: "كتيغ", gloss: "a lot (uvular r)", region: "Northern", type: "Sound", note: "The Moslawi [ʁ] for r, sometimes written with غ." },
  { form: "وش", gloss: "what?", region: "Anbari", type: "Lexical", note: "Planned class pending verified labeled data. Shared with western desert speech." },
  { form: "تبي", gloss: "you want", region: "Anbari", type: "Lexical", note: "Planned class. Baghdad says تريد." },
  { form: "هسا", gloss: "now", region: "Anbari", type: "Lexical", note: "Planned class. Also written هسع." },
  { form: "ترى", gloss: "look, you know", region: "Anbari", type: "Lexical", note: "Planned class." },
  { form: "زلمة", gloss: "man, guy", region: "Anbari", type: "Lexical", note: "Planned class. Also Levantine, reflecting western ties." },
  { form: "گال", gloss: "/q/ said as [g], 'he said'", region: "Shared", type: "Sound", note: "Gelet feature of Baghdad, the south and Anbar. Its absence points north." },
  { form: "پ ڤ", gloss: "loan sounds /p/ and /v/", region: "Shared", type: "Sound", note: "In words like پنچر and ڤيديو. The normaliser never replaces them." },
];

const REGIONS = [...DIALECTS, SHARED];
const TYPES = ["Lexical", "Grammar", "Sound"];
const meta = (key) => byKey[key] ?? PLANNED_REGIONS[key] ?? SHARED;

export default function DialectLexicon({ onPick, health = null, onClose = null, isDrawer = false }) {
  const [region, setRegion] = useState("All");
  const [type, setType] = useState("All");
  const [query, setQuery] = useState("");

  const rows = useMemo(() => {
    const q = query.trim().toLowerCase();
    return ENTRIES.filter(
      (e) =>
        (region === "All" || e.region === region) &&
        (type === "All" || e.type === type) &&
        (!q || e.form.includes(q) || e.gloss.toLowerCase().includes(q) || e.note.toLowerCase().includes(q))
    );
  }, [region, type, query]);

  const chip = (active) =>
    `rounded-full border px-3 py-1 text-sm transition-colors ${active ? "border-ink bg-ink text-paper" : "border-line bg-white hover:border-ink"}`;

  const anbariActive = isDialectActive("Anbari", health);
  const meActive = isDialectActive("Middle_Euphrates", health);

  return (
    <section className={isDrawer ? "bg-paper p-5 sm:p-8" : "border-t-2 border-ink bg-white"}>
      <div className={isDrawer ? "" : "mx-auto max-w-6xl px-5 py-12 sm:px-8"}>
        <div className="flex items-start justify-between gap-4">
          <div>
            <h2 className="text-3xl font-bold">Dialect markers</h2>
            <p className="mt-2 max-w-2xl text-muted">
              A short field guide to the words and sounds the models tend to rely on. Markers overlap across regions, so none decides a prediction alone. Select a word to send it to the Identifier.
            </p>
          </div>
          {onClose && (
            <button
              type="button"
              onClick={onClose}
              aria-label="Close lexicon drawer"
              className="rounded-full border border-line bg-white px-4 py-1.5 text-sm font-medium hover:border-ink"
            >
              Close (Esc)
            </button>
          )}
        </div>

        {(!anbariActive || !meActive) && (
          <p className="mt-4 rounded-lg border border-line bg-paper px-4 py-2.5 text-sm text-muted">
            Model scope note:{" "}
            {!anbariActive && <span><strong>Anbari</strong> is planned (no verified training data yet). </span>}
            {!meActive && <span><strong>Middle_Euphrates</strong> is also planned (candidate pool awaiting human review, not active in the classifier).</span>}
          </p>
        )}

        <div className="mt-6 flex flex-wrap items-center gap-2">
          {["All", ...REGIONS.map((r) => r.key)].map((r) => (
            <button key={r} type="button" onClick={() => setRegion(r)} className={chip(region === r)} aria-pressed={region === r}>
              {r !== "All" && <span className="mr-1.5 inline-block h-2 w-2 rounded-full" style={{ background: meta(r).color }} />}
              {r}
              {r === "Anbari" && !anbariActive ? " (planned)" : ""}
            </button>
          ))}
          <span className="mx-1 hidden h-5 w-px bg-line sm:inline-block" />
          {["All", ...TYPES].map((t) => (
            <button key={t} type="button" onClick={() => setType(t)} className={chip(type === t)} aria-pressed={type === t}>
              {t === "All" ? "Every type" : t}
            </button>
          ))}
          <input
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search"
            aria-label="Search markers"
            dir="auto"
            className="ml-auto w-full rounded-full border border-line bg-white px-4 py-1.5 text-sm focus:border-ink focus:outline-none sm:w-48"
          />
        </div>

        <div className="mt-6 overflow-x-auto">
          <table className="w-full min-w-[600px] text-left">
            <thead className="text-sm text-muted">
              <tr className="border-b border-ink">
                <th className="py-2 pr-4 font-normal">Marker</th>
                <th className="py-2 pr-4 font-normal">Meaning</th>
                <th className="py-2 pr-4 font-normal">Region</th>
                <th className="py-2 pr-4 font-normal">Type</th>
                <th className="py-2 font-normal">Note</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((e) => {
                const insertable = !e.form.includes("←") && e.type !== "Sound";
                const planned = e.region !== "Shared" && !isDialectActive(e.region, health);
                return (
                  <tr key={e.form + e.region} className={`border-b border-line align-top ${planned ? "opacity-75" : ""}`}>
                    <td className="py-3 pr-4">
                      {insertable ? (
                        <button
                          type="button"
                          onClick={() => onPick(e.form)}
                          lang="ar"
                          className="rounded px-1 text-2xl font-medium hover:bg-line"
                          title="Add to the text box"
                          style={{ color: meta(e.region).color }}
                        >
                          {e.form}
                        </button>
                      ) : (
                        <span lang="ar" className="px-1 text-2xl font-medium" style={{ color: meta(e.region).color }}>
                          {e.form}
                        </span>
                      )}
                    </td>
                    <td className="py-3 pr-4">{e.gloss}</td>
                    <td className="whitespace-nowrap py-3 pr-4">
                      {e.region}
                      {planned && <span className="ml-1.5 text-xs text-muted">(planned)</span>}
                    </td>
                    <td className="py-3 pr-4">{e.type}</td>
                    <td className="py-3 text-sm text-muted">{e.note}</td>
                  </tr>
                );
              })}
              {rows.length === 0 && (
                <tr>
                  <td colSpan={5} className="py-6 text-muted">
                    No markers match. Clear the search or pick another region.
                  </td>
                </tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
