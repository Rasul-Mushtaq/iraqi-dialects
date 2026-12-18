import { useEffect, useRef, useState } from "react";
import { byKey } from "../dialects.js";

const MAX_SECONDS = 30;
const AUDIO_EXT = /\.(wav|mp3|ogg|oga|opus|webm|m4a|flac|aac)$/i;

function pickMime() {
  if (typeof MediaRecorder === "undefined") return "";
  return ["audio/webm;codecs=opus", "audio/ogg;codecs=opus", "audio/webm", "audio/mp4"].find((m) => MediaRecorder.isTypeSupported(m)) || "";
}

async function computePeaks(blob, bins = 120) {
  try {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    const ctx = new Ctx();
    const buf = await ctx.decodeAudioData(await blob.arrayBuffer());
    ctx.close();
    const data = buf.getChannelData(0);
    const step = Math.max(1, Math.floor(data.length / bins));
    const out = [];
    for (let i = 0; i < bins; i++) {
      let max = 0;
      for (let j = i * step; j < Math.min(data.length, (i + 1) * step); j++) max = Math.max(max, Math.abs(data[j]));
      out.push(max);
    }
    const top = Math.max(...out) || 1;
    return out.map((v) => v / top);
  } catch {
    return [];
  }
}

function Waveform({ peaks, color }) {
  if (!peaks?.length) return null;
  const w = peaks.length * 4;
  return (
    <svg viewBox={`0 0 ${w} 60`} preserveAspectRatio="none" className="h-16 w-full" aria-hidden="true">
      {peaks.map((p, i) => {
        const h = Math.max(1.5, p * 56);
        return <rect key={i} x={i * 4} y={30 - h / 2} width={2.5} height={h} rx={1} fill={color} />;
      })}
    </svg>
  );
}

export default function AudioRecorder({
  onAnalyze,
  loading,
  result,
  actionLabel = "Analyze voice",
  loadingLabel = "Analyzing…",
  showTranscribeToggle = true,
  children = null,
}) {
  const [recording, setRecording] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [clip, setClip] = useState(null);
  const [peaks, setPeaks] = useState([]);
  const [transcribe, setTranscribe] = useState(true);
  const [dragOver, setDragOver] = useState(false);
  const [err, setErr] = useState("");
  const recorderRef = useRef(null);
  const chunksRef = useRef([]);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const fileRef = useRef(null);

  useEffect(
    () => () => {
      clearInterval(timerRef.current);
      streamRef.current?.getTracks().forEach((t) => t.stop());
    },
    []
  );
  useEffect(() => () => clip?.url && URL.revokeObjectURL(clip.url), [clip]);

  async function loadClip(blob, filename) {
    setErr("");
    setClip({ blob, filename, url: URL.createObjectURL(blob) });
    setPeaks(await computePeaks(blob));
  }

  function stop() {
    clearInterval(timerRef.current);
    if (recorderRef.current?.state === "recording") recorderRef.current.stop();
    setRecording(false);
  }

  async function start() {
    setErr("");
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setErr("This browser cannot record audio. Upload a file instead.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true } });
      streamRef.current = stream;
      const mime = pickMime();
      const rec = new MediaRecorder(stream, mime ? { mimeType: mime } : undefined);
      chunksRef.current = [];
      rec.ondataavailable = (e) => e.data.size && chunksRef.current.push(e.data);
      rec.onstop = () => {
        const type = rec.mimeType || "audio/webm";
        const ext = type.includes("ogg") ? "ogg" : type.includes("mp4") ? "m4a" : "webm";
        loadClip(new Blob(chunksRef.current, { type }), `recording.${ext}`);
        stream.getTracks().forEach((t) => t.stop());
      };
      rec.start(250);
      recorderRef.current = rec;
      setRecording(true);
      setSeconds(0);
      const t0 = Date.now();
      timerRef.current = setInterval(() => {
        const s = (Date.now() - t0) / 1000;
        setSeconds(s);
        if (s >= MAX_SECONDS) stop();
      }, 200);
    } catch {
      setErr("Microphone access was blocked. Allow it in the browser's site settings, or upload a file.");
    }
  }

  function acceptFile(file) {
    if (!file) return;
    if (!file.type.startsWith("audio") && !AUDIO_EXT.test(file.name)) {
      setErr(`${file.name} is not an audio file. Use WAV, MP3, OGG, WebM, M4A or FLAC.`);
      return;
    }
    loadClip(file, file.name);
  }

  const shownPeaks = result?.waveform_peaks?.length ? result.waveform_peaks : peaks;
  const waveColor = result ? byKey[result.predicted_dialect]?.color ?? "#000" : "#000";
  const mmss = `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;

  return (
    <div>
      <div className="flex items-center gap-4 rounded-lg border-2 border-ink bg-white p-4">
        <button
          type="button"
          onClick={recording ? stop : start}
          aria-pressed={recording}
          className={`flex h-16 w-16 shrink-0 items-center justify-center rounded-full transition-colors ${recording ? "bg-red-700" : "bg-ink"}`}
          aria-label={recording ? "Stop recording" : "Start recording"}
        >
          {recording ? <span className="h-5 w-5 rounded-sm bg-white" /> : <span className="h-6 w-6 rounded-full bg-white" />}
        </button>
        <div>
          <p className="font-medium">{recording ? "Recording" : "Record your voice"}</p>
          <p className="text-sm text-muted">
            {recording ? `${mmss} of 0:${MAX_SECONDS}` : `Speak naturally for 3 to ${MAX_SECONDS} seconds.`}
          </p>
        </div>
      </div>

      <div
        onDragOver={(e) => {
          e.preventDefault();
          setDragOver(true);
        }}
        onDragLeave={() => setDragOver(false)}
        onDrop={(e) => {
          e.preventDefault();
          setDragOver(false);
          acceptFile(e.dataTransfer.files?.[0]);
        }}
        className={`mt-3 rounded-lg border-2 border-dashed px-4 py-5 text-center transition-colors ${dragOver ? "border-ink bg-line/60" : "border-line"}`}
      >
        <p className="text-sm text-muted">
          Drop an audio file here or{" "}
          <button type="button" onClick={() => fileRef.current?.click()} className="font-medium text-ink underline underline-offset-4">
            choose one
          </button>
        </p>
        <input ref={fileRef} type="file" accept="audio/*" className="hidden" onChange={(e) => acceptFile(e.target.files?.[0])} />
      </div>

      {err && <p role="alert" className="mt-3 text-sm text-red-800">{err}</p>}

      {clip && (
        <div className="mt-6 rounded-lg border border-line bg-white p-4">
          <div className="mb-2 flex items-baseline justify-between gap-3">
            <p className="truncate font-medium">{clip.filename}</p>
            {result?.duration_sec != null && (
              <p className="shrink-0 text-sm text-muted">
                {result.duration_sec}s, {result.num_chunks} window{result.num_chunks === 1 ? "" : "s"}
              </p>
            )}
          </div>
          <Waveform peaks={shownPeaks} color={waveColor} />
          <audio controls src={clip.url} className="mt-3 w-full" />
          {children}
          <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
            {showTranscribeToggle ? (
              <label className="flex items-center gap-2 text-sm">
                <input type="checkbox" checked={transcribe} onChange={(e) => setTranscribe(e.target.checked)} className="h-4 w-4 accent-black" />
                Show a Whisper transcript
              </label>
            ) : (
              <span className="text-xs text-muted">Uses local Whisper STT before translation</span>
            )}
            <button
              type="button"
              onClick={() => onAnalyze(clip.blob, clip.filename, transcribe)}
              disabled={loading || recording}
              className="rounded-full bg-ink px-6 py-2.5 font-medium text-paper disabled:opacity-30"
            >
              {loading ? loadingLabel : actionLabel}
            </button>
          </div>
        </div>
      )}

      {result?.transcript && showTranscribeToggle && (
        <div className="mt-6">
          <p className="mb-2 font-medium">Transcript</p>
          <p lang="ar" dir="rtl" className="rounded-lg border border-line bg-white p-4 text-xl">
            {result.transcript}
          </p>
        </div>
      )}
    </div>
  );
}
