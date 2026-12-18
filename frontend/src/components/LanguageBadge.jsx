import { LANGUAGE_META } from "../dialects.js";

export default function LanguageBadge({ code, className = "" }) {
  if (!code) return null;
  const normalized = String(code).toLowerCase();
  const meta = LANGUAGE_META[normalized] || LANGUAGE_META.unknown;

  return (
    <span
      className={`inline-flex items-center gap-2 rounded-full border border-line bg-paper px-3 py-1 text-xs font-medium text-ink ${className}`}
    >
      <span className="h-2 w-2 rounded-full" style={{ background: meta.color }} aria-hidden="true" />
      <span>{meta.label}</span>
    </span>
  );
}
