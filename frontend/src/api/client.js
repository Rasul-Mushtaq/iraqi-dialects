const BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

async function handle(res) {
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) msg = typeof body.detail === "string" ? body.detail : body.detail.map((d) => d.msg).join("; ");
    } catch {
      /* non-JSON error body */
    }
    throw new Error(msg);
  }
  return res.json();
}

export function getHealth() {
  return fetch(`${BASE}/api/health`).then(handle);
}

export function predictText(text, modelType) {
  return fetch(`${BASE}/api/predict/text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, model_type: modelType }),
  }).then(handle);
}

export function predictAudio(blob, filename, modelType, transcribe = true) {
  const form = new FormData();
  form.append("file", blob, filename);
  form.append("model_type", modelType);
  form.append("transcribe", String(transcribe));
  return fetch(`${BASE}/api/predict/audio`, { method: "POST", body: form }).then(handle);
}
