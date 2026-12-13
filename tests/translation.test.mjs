import test from "node:test";
import assert from "node:assert/strict";
import {applyTranslation} from "../tools/translation/headline.mjs";

test("Reject unpublishable model output without losing the original", () => {
  for (const result of ["", null, "   ", "a".repeat(520), "And again ".repeat(6)]) {
    const row = {title:"Anuncio",translated:false};
    assert.equal(applyTranslation(row,result,"es","model"),false);
    assert.deepEqual(row,{title:"Anuncio",translated:false});
  }
});

test("A translation keeps its original and language", () => {
  const row = {title:"Nieuws",language:"nl"};
  assert.equal(applyTranslation(row," News ","nl","model"),true);
  assert.deepEqual(row,{title:"News",original_title:"Nieuws",language:"nl",
    original_language:"nl",translated:true,translation_model:"model"});
});
