export const DIALECTS = [
  { key: "Baghdadi", ar: "بغدادي", region: "Central Iraq, Baghdad", color: "#1F4FA3", hasData: true },
  { key: "Southern", ar: "جنوبي", region: "Basra, Nasiriyah, Amarah, Najaf", color: "#2F7D4F", hasData: true },
  { key: "Northern", ar: "موصلي", region: "Mosul, qeltu speech", color: "#7A3E8E", hasData: true },
  { key: "Anbari", ar: "أنباري", region: "Ramadi and western Iraq", color: "#C47F17", hasData: false },
];

export const PLANNED_REGIONS = {
  Middle_Euphrates: {
    key: "Middle_Euphrates",
    ar: "الفرات الأوسط",
    region: "Najaf, Karbala, Babil, Diwaniyah, Samawah",
    color: "#C47F17",
    hasData: false,
  },
};

export const byKey = Object.fromEntries(DIALECTS.map((d) => [d.key, d]));

export function getDialectMeta(key) {
  return byKey[key] ?? PLANNED_REGIONS[key] ?? { key, ar: "", region: "", color: "#55534E", hasData: false };
}

export function isDialectActive(key, health) {
  if (Array.isArray(health?.labels) && health.labels.length > 0) {
    return health.labels.includes(key);
  }
  return Boolean(byKey[key]?.hasData);
}

export function alpha(hex, a) {
  const clean = (hex || "#55534E").replace("#", "");
  const n = parseInt(clean, 16);
  return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${a})`;
}

export const LANGUAGE_META = {
  iraqi_arabic: { label: "Iraqi Arabic", dir: "rtl", lang: "ar", bcp47: "ar-IQ", color: "#1F4FA3" },
  kurdish_sorani: { label: "Kurdish (Sorani)", dir: "rtl", lang: "ckb", bcp47: "ckb", color: "#2F7D4F" },
  kurdish_kurmanji: { label: "Kurdish (Kurmanji)", dir: "ltr", lang: "kmr", bcp47: "ku", color: "#7A3E8E" },
  english: { label: "English", dir: "ltr", lang: "en", bcp47: "en-US", color: "#55534E" },
  msa: { label: "MSA", dir: "rtl", lang: "ar", bcp47: "ar-SA", color: "#55534E" },
  unknown: { label: "Unknown", dir: "auto", lang: "und", bcp47: "en-US", color: "#55534E" },
};

export const TRANSLATION_TARGETS = [
  { key: "Baghdadi", short: "Baghdadi", ar: "بغدادي", dir: "rtl", lang: "ar", bcp47: "ar-IQ", color: "#1F4FA3", group: "Iraqi Arabic" },
  { key: "Southern", short: "Southern", ar: "جنوبي", dir: "rtl", lang: "ar", bcp47: "ar-IQ", color: "#2F7D4F", group: "Iraqi Arabic" },
  { key: "Northern", short: "Northern", ar: "موصلي", dir: "rtl", lang: "ar", bcp47: "ar-IQ", color: "#7A3E8E", group: "Iraqi Arabic" },
  { key: "MSA", short: "MSA", ar: "فصحى", dir: "rtl", lang: "ar", bcp47: "ar-SA", color: "#55534E", group: "Arabic" },
  { key: "Kurdish (Sorani)", short: "Sorani", ar: "سۆرانی", dir: "rtl", lang: "ckb", bcp47: "ckb", color: "#2F7D4F", group: "Kurdish" },
  { key: "Kurdish (Kurmanji)", short: "Kurmanji", ar: "Kurmancî", dir: "ltr", lang: "kmr", bcp47: "ku", color: "#7A3E8E", group: "Kurdish" },
  { key: "English", short: "English", ar: "EN", dir: "ltr", lang: "en", bcp47: "en-US", color: "#000000", group: "English" },
];

export const targetByKey = Object.fromEntries(TRANSLATION_TARGETS.map((t) => [t.key, t]));

// Illustrative sentences written to carry each region's markers.
export const SAMPLES = [
  { city: "Baghdad", label: "Baghdadi", text: "شلونك عيني؟ هسه دا اروح للشغل، ماكو وكت اگعد وياك." },
  { city: "Basra", label: "Southern", text: "يمه شبيك ضايج؟ چا ليش ما جيت ويانه البارحة؟" },
  { city: "Mosul", label: "Northern", text: "إيش قلتو؟ أنا رحتو للسوق وما لقيتو شي، كتيغ زحمة." },
  { city: "Ramadi", label: "Anbari", text: "وش تبي يا زلمة؟ ترى الجماعة گالوا بيجون عاد." },
];

export const TRANSLATION_SAMPLES = [
  { label: "Baghdadi", dir: "rtl", lang: "ar", text: "هسه دا اروح للسوك، تريد اجيبلك شي؟" },
  { label: "Sorani", dir: "rtl", lang: "ckb", text: "سڵاو، چۆنی؟ ئەمڕۆ کەشوهەوا زۆر خۆشە." },
  { label: "Kurmanji", dir: "ltr", lang: "kmr", text: "Silav heval, tu çawa yî? Îro hewa gelek xweş e." },
  { label: "English", dir: "ltr", lang: "en", text: "What is going on today? I am heading out right now." },
];

export const MODEL_LABELS = {
  text: { baseline: "SVM, TF-IDF n-grams", transformer: "MARBERTv2" },
  audio: { baseline: "MFCC, random forest", transformer: "Wav2Vec2-XLSR" },
};

export const MODEL_IDS = {
  text: { baseline: "svm", transformer: "marbert" },
  audio: { baseline: "mfcc", transformer: "wav2vec2" },
};
