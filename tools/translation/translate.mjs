// Translate a directly supplied publisher record before an editor publishes it.
import { readFile } from "node:fs/promises";
import { env, pipeline } from "@huggingface/transformers";

const models = {
  ar: "Xenova/opus-mt-ar-en",
  zh: "Xenova/opus-mt-zh-en",
  ru: "Xenova/opus-mt-ru-en",
  es: "Xenova/opus-mt-es-en",
  fr: "Xenova/opus-mt-fr-en",
  hi: "Xenova/opus-mt-hi-en",
  ja: "Xenova/opus-mt-ja-en",
  ko: "Xenova/opus-mt-ko-en",
  pt: "Xenova/opus-mt-ROMANCE-en"
};

function chunks(text, language) {
  const sentences = new Intl.Segmenter(language, { granularity: "sentence" });
  const words = new Intl.Segmenter(language, { granularity: "word" });
  const result = [];
  for (const { segment } of sentences.segment(text)) {
    let chunk = "";
    for (const { segment: word } of words.segment(segment)) {
      if (word.length > 300) throw Error("A single word exceeds the model input limit");
      if (chunk.length + word.length > 300 && chunk.trim()) {
        result.push(chunk.trim());
        chunk = "";
      }
      chunk += word;
    }
    if (chunk.trim()) result.push(chunk.trim());
  }
  return result;
}

async function main() {
  if (process.argv.length !== 3) throw Error("Usage: node translate.mjs publisher-draft.json");
  const draft = JSON.parse(await readFile(process.argv[2], "utf8"));
  if (draft.kind !== "publisher" || draft.translation_authorized !== true) {
    throw Error("Expected a directly supplied publisher record with translation_authorized set to true");
  }
  const url = new URL(draft.url);
  if (url.protocol !== "https:" || /(^|\.)(t\.me|telegram\.me|telegram\.org|telegram\.dog|telegra\.ph)$/i.test(url.hostname)) {
    throw Error("Enter the direct publisher's HTTPS source URL");
  }
  const language = draft.original_language;
  if (!Object.hasOwn(models, language)) throw Error("Supported original_language codes are ar, es, fr, hi, ja, ko, pt, ru and zh");
  for (const [key, limit] of [["original_title", 500], ["original_summary", 5000]]) {
    if (typeof draft[key] !== "string" || !draft[key].trim() || draft[key].length > limit) {
      throw Error("Invalid " + key);
    }
  }
  env.allowRemoteModels = process.env.INTELMAP_TRANSLATION_OFFLINE !== "1";
  if (process.env.INTELMAP_MODEL_CACHE) env.cacheDir = process.env.INTELMAP_MODEL_CACHE;
  const translator = await pipeline("translation", models[language], { dtype: "q8", device: "cpu" });
  async function translate(source) {
    const parts = [];
    for (const chunk of chunks(source, language)) {
      const input = language === "pt" ? ">>pt<< " + chunk : chunk;
      const [output] = await translator(input, { max_new_tokens: 400 });
      const text = output?.translation_text?.trim();
      if (!text) throw Error("Model returned an empty translation");
      parts.push(text);
    }
    return parts.join(" ");
  }
  try {
    const title = await translate(draft.original_title);
    const summary = await translate(draft.original_summary);
    process.stdout.write(JSON.stringify({ ...draft, language: "en", translated: true, title, summary }, null, 2) + "\n");
  } finally {
    await translator.dispose();
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
