const BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message, { status = 0, code = "request_failed" } = {}) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
  }
}

async function handle(res) {
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    let code = `http_${res.status}`;
    try {
      const body = await res.json();
      if (body?.code) code = String(body.code);
      if (body?.detail) {
        msg = typeof body.detail === "string" ? body.detail : body.detail.map((d) => d.msg).join("; ");
      }
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(msg, { status: res.status, code });
  }
  return res.json();
}

export function getHealth({ signal } = {}) {
  return fetch(`${BASE}/api/health`, { signal }).then(handle);
}

export function predictText(text, modelType, { signal } = {}) {
  return fetch(`${BASE}/api/predict/text`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, model_type: modelType }),
    signal,
  }).then(handle);
}

export function predictBatch(texts, modelType, { signal } = {}) {
  return fetch(`${BASE}/api/predict/batch`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ texts, model_type: modelType }),
    signal,
  }).then(handle);
}

export function predictAudio(blob, filename, modelType, transcribe = true, { signal } = {}) {
  const form = new FormData();
  form.append("file", blob, filename);
  form.append("model_type", modelType);
  form.append("transcribe", String(transcribe));
  return fetch(`${BASE}/api/predict/audio`, { method: "POST", body: form, signal }).then(handle);
}

export function translateText({ text, targets, mode = "natural", sourceLanguage = "auto" }, { signal } = {}) {
  return fetch(`${BASE}/api/translate`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      targets,
      mode,
      source_language: sourceLanguage,
    }),
    signal,
  }).then(handle);
}

export function voiceTranslate(blob, filename, { targetLanguages, sourceLanguage = "auto", mode = "natural", dialectModel = "svm" }, { signal } = {}) {
  const form = new FormData();
  form.append("file", blob, filename);
  form.append("target_languages", targetLanguages.join(","));
  form.append("source_language", sourceLanguage);
  form.append("mode", mode);
  form.append("dialect_model", dialectModel);
  return fetch(`${BASE}/api/voice-translate`, { method: "POST", body: form, signal }).then(handle);
}

export function chatTutor(payload, { signal } = {}) {
  return fetch(`${BASE}/api/chat`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  }).then(handle);
}

export function gameTurn(payload, { signal } = {}) {
  return fetch(`${BASE}/api/game/turn`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
    signal,
  }).then(handle);
}

export async function fetchTtsAudio({ text, language, voice = null }, { signal } = {}) {
  const res = await fetch(`${BASE}/api/tts`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, language, voice }),
    signal,
  });
  if (!res.ok) await handle(res);
  return res.blob();
}
