export default function OpenRouterBanner({ configured, feature }) {
  if (configured !== false) return null;
  return (
    <div
      role="status"
      className="mb-5 rounded-xl border border-ochre/50 bg-[#FDF8EE] px-4 py-3 text-sm text-[#6E4509]"
    >
      <p className="font-medium">OpenRouter key not configured on backend</p>
      <p className="mt-1">
        {feature} needs <code className="rounded bg-white/80 px-1 py-0.5 text-xs">OPENROUTER_API_KEY</code> in{" "}
        <code className="rounded bg-white/80 px-1 py-0.5 text-xs">backend/.env</code>. Copy{" "}
        <code className="rounded bg-white/80 px-1 py-0.5 text-xs">backend/.env.example</code> to{" "}
        <code className="rounded bg-white/80 px-1 py-0.5 text-xs">backend/.env</code>, add your key, and restart uvicorn. Local dialect classification stays active without a key.
      </p>
    </div>
  );
}
