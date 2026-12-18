export const DIALECTS = [
  { key: "Baghdadi", ar: "بغدادي", region: "Central Iraq, Baghdad", color: "#1F4FA3", hasData: true },
  { key: "Southern", ar: "جنوبي", region: "Basra, Nasiriyah, Amarah, Najaf", color: "#2F7D4F", hasData: true },
  { key: "Northern", ar: "موصلي", region: "Mosul, qeltu speech", color: "#7A3E8E", hasData: true },
  { key: "Anbari", ar: "أنباري", region: "Ramadi and western Iraq", color: "#C47F17", hasData: false },
];

export const EXTRA_DIALECT_META = {
  Middle_Euphrates: {
    key: "Middle_Euphrates",
    ar: "الفرات الأوسط",
    region: "Najaf, Karbala, Babil, Diwaniyah, Samawah",
    color: "#B45309",
    hasData: true,
  },
};

export const byKey = Object.fromEntries(DIALECTS.map((d) => [d.key, d]));

export function getDialectMeta(key) {
  return byKey[key] ?? EXTRA_DIALECT_META[key] ?? { key, ar: "", region: "", color: "#55534E", hasData: true };
}

export function isDialectActive(key, health) {
  if (Array.isArray(health?.labels) && health.labels.length > 0) {
    return health.labels.includes(key);
  }
  return Boolean(byKey[key]?.hasData);
}

export function alpha(hex, a) {
  const n = parseInt(hex.slice(1), 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}

// Illustrative sentences written to carry each region's markers.
export const SAMPLES = [
  { city: "Baghdad", label: "Baghdadi", text: "شلونك عيني؟ هسه دا اروح للشغل، ماكو وكت اگعد وياك." },
  { city: "Basra", label: "Southern", text: "يمه شبيك ضايج؟ چا ليش ما جيت ويانه البارحة؟" },
  { city: "Mosul", label: "Northern", text: "إيش قلتو؟ أنا رحتو للسوق وما لقيتو شي، كتيغ زحمة." },
  { city: "Ramadi", label: "Anbari", text: "وش تبي يا زلمة؟ ترى الجماعة گالوا بيجون عاد." },
];

export const MODEL_LABELS = {
  text: { baseline: "SVM, TF-IDF n-grams", transformer: "MARBERTv2" },
  audio: { baseline: "MFCC, random forest", transformer: "Wav2Vec2-XLSR" },
};
export const MODEL_IDS = {
  text: { baseline: "svm", transformer: "marbert" },
  audio: { baseline: "mfcc", transformer: "wav2vec2" },
};
