// Translate only feed headlines, preserving the source title and language for audit.
import { readFile, rename, writeFile } from "node:fs/promises";
import { resolve } from "node:path";
import { env, pipeline } from "@huggingface/transformers";

const models = {
  ar: "Xenova/opus-mt-ar-en", es: "Xenova/opus-mt-es-en", fr: "Xenova/opus-mt-fr-en",
  hi: "Xenova/opus-mt-hi-en", ja: "Xenova/opus-mt-ja-en", ko: "Xenova/opus-mt-ko-en",
  nl: "Xenova/opus-mt-nl-en",
  pt: "Xenova/opus-mt-ROMANCE-en", ru: "Xenova/opus-mt-ru-en", zh: "Xenova/opus-mt-zh-en"
};

async function main() {
  if (process.argv.length !== 3) throw Error("Usage: node translate-feed.mjs web/data/feed.json");
  const path = resolve(process.argv[2]);
  const feed = JSON.parse(await readFile(path, "utf8"));
  if (!Array.isArray(feed.items) || !Array.isArray(feed.sources)) throw Error("Expected a newsroom feed snapshot");
  const connected = new Set(feed.sources.filter(source => source.kind && source.status !== "curated").map(source => source.id));
  const rows = feed.items.flatMap(item => [item, ...(Array.isArray(item.coverage) ? item.coverage : [])]);
  const groups = new Map();
  for (const row of rows) {
    const language = row.original_language || row.language;
    if (!connected.has(row.source_id) || row.translated || !Object.hasOwn(models,language) || !row.title || row.title.length > 500) continue;
    if (!groups.has(language)) groups.set(language, []);
    groups.get(language).push(row);
  }
  env.allowRemoteModels = process.env.INTELMAP_TRANSLATION_OFFLINE !== "1";
  if (process.env.INTELMAP_MODEL_CACHE) env.cacheDir = process.env.INTELMAP_MODEL_CACHE;
  let translatedCount = 0;
  for (const [language, candidates] of groups) {
    const model = models[language];
    let translator;
    try {
      translator = await pipeline("translation", model, { dtype: "q8", device: "cpu" });
      for (const row of candidates) {
        const input = language === "pt" ? ">>pt<< " + row.title : row.title;
        const [output] = await translator(input, { max_new_tokens: 160 });
        const translated = output?.translation_text?.trim();
        if (!translated) throw Error(`Empty ${language} headline translation for ${row.id}`);
        row.original_title = row.title;
        row.original_language = language;
        row.title = translated;
        row.translated = true;
        row.translation_model = model;
        translatedCount++;
      }
    } catch (error) {
      console.warn(`Translation interrupted for ${language}. Keeping remaining original headlines. ${error.message}`);
      process.exitCode = 1;
    } finally {
      await translator?.dispose();
    }
  }
  const temporary = path + ".translated.tmp";
  await writeFile(temporary, JSON.stringify(feed, null, 2) + "\n", "utf8");
  await rename(temporary, path);
  process.stdout.write(`Translated ${translatedCount} headlines.\n`);
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
