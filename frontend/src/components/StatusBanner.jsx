export default function StatusBanner({ error, onRetry, retryLabel = "Retry" }) {
  if (!error) return null;
  const isMissingKey = error.code === "missing_openrouter_key";
  const message = typeof error === "string" ? error : error.message || "Request failed.";

  return (
    <div
      role="alert"
      className={`mt-4 border-l-4 px-4 py-3 text-sm ${
        isMissingKey
          ? "border-ochre bg-amber-50/70 text-ink"
          : "border-red-700 bg-red-50 text-red-950"
      }`}
    >
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="font-medium">
            {isMissingKey ? "OpenRouter API key not configured" : "Could not complete request"}
          </p>
          <p className="mt-0.5 text-muted">{message}</p>
          {isMissingKey && (
            <p className="mt-1.5 text-xs text-muted">
              Copy <code className="rounded bg-white px-1 py-0.5 border border-line">backend/.env.example</code> to{" "}
              <code className="rounded bg-white px-1 py-0.5 border border-line">backend/.env</code>, set{" "}
              <code className="rounded bg-white px-1 py-0.5 border border-line">OPENROUTER_API_KEY</code>, and restart uvicorn.
              Local dialect identification remains available offline.
            </p>
          )}
        </div>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="shrink-0 rounded-full border border-ink bg-white px-3.5 py-1 text-xs font-medium text-ink hover:bg-ink hover:text-paper transition-colors"
          >
            {retryLabel}
          </button>
        )}
      </div>
    </div>
  );
}
