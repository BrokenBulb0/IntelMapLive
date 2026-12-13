import {make, button, fullDate} from "./dom.js";
import {statement} from "./reporting.js";

export const note = text => make("p","page-note",text);
export function link(label,hash,className = "text-action") {
  const a = make("a",className,label);
  a.href = hash;
  return a;
}
export function heading(parent,title,description,eyebrow) {
  const bar = make("header","page-head");
  const copy = make("div");
  if (eyebrow) copy.append(eyebrow);
  const h = make("h1","",title);
  h.id = "page-title";
  h.tabIndex = -1;
  copy.append(h,note(description));
  const actions = make("div","page-actions");
  bar.append(copy,actions);
  parent.append(bar);
  return actions;
}
export function panel(title) {
  const section = make("section","page-panel");
  section.append(make("h2","",title));
  return section;
}
export function select(label,choices,initial,onChange) {
  const field = make("select","page-input");
  field.setAttribute("aria-label",label);
  for (const [value,text] of choices) field.append(new Option(text,value));
  field.value = initial;
  if (field.selectedIndex === -1) field.selectedIndex = 0;
  field.addEventListener("change",() => onChange(field.value));
  return field;
}
export function search(label,term,onChange) {
  const input = make("input","page-input");
  input.type = "search";
  input.setAttribute("aria-label",label);
  input.placeholder = label;
  input.value = term;
  input.addEventListener("input",() => onChange(input.value));
  return input;
}
export function titleLine(ctx,item) {
  const title = make("span","entry-title",ctx.headline(item));
  title.lang = ctx.headlineLanguage(item);
  title.dir = "auto";
  return title;
}
export function byline(ctx,item) {
  const details = [item.source_name, item.time_basis === "source_updated" ? "Updated by publisher" : "",
    fullDate(item.published_at)];
  if (item.translated && !ctx.useOriginal(item)) details.push("Machine translation");
  if (item.archive || Date.now() - Date.parse(item.published_at) > 90 * 86400000) details.push("Archive");
  const statuses = item.status ? [item.status] : (item.edition_ids || [item.source_id]).map(id => ctx.status.get(id));
  if (item.cached || statuses.some(status => ["stale","unavailable"].includes(status))) details.push("Cached");
  return details.filter(Boolean).join(" · ");
}
export function entry(ctx,item,label) {
  const row = button(null,"page-entry",() => ctx.openStory(item,row));
  const place = item.country_code ? ctx.countryName(item.country_code) : item.region;
  row.append(make("span","entry-tag",label || [place,statement(item) ? "Statement" : item.topic].filter(Boolean).join(" · ")),
    titleLine(ctx,item),make("span","entry-byline",byline(ctx,item)));
  return row;
}
export function entries(ctx,parent,items,empty) {
  if (!items.length) parent.append(note(empty));
  else for (const item of items) parent.append(entry(ctx,item));
}
