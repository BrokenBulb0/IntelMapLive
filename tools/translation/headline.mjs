// Keep the original untouched if a model emits an empty string, a loop or a
// result outside the public headline size budget.
export function applyTranslation(row, text, language, model) {
  const title = typeof text === "string" ? text.trim() : "";
  if (!title || [...title].length > 500 || /(.{6,}?)\1{3}/iu.test(title)) return false;
  Object.assign(row, {original_title: row.title, original_language: language,
    title, translated: true, translation_model: model});
  return true;
}
