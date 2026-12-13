import {make,button,fullDate} from "./dom.js";
import {searchHistory,statement} from "./reporting.js";
import {byline,heading,link,note,search,select,titleLine} from "./views.js";

export function historicalEntry(ctx,item) {
  const row = make("details","past-row");
  row.dataset.id = item.id;
  const head = make("summary","page-entry");
  const place = item.country_code ? ctx.countryName(item.country_code) : item.region;
  const tags = [place,statement(item) ? "Official statement" : "Report"];
  if (item.revisions.length) tags.push("Revised headline");
  head.append(make("span","entry-tag",tags.filter(Boolean).join(" · ")),titleLine(ctx,item),
    make("span","entry-byline",byline(ctx,item)));
  row.append(head);
  const body = make("div","past-info");
  if (item.translated) {
    const alt = note(ctx.useOriginal(item) ? item.title : item.original_title);
    alt.lang = ctx.useOriginal(item) ? "en" : item.original_language || item.language;
    alt.dir = "auto";
    body.append(make("strong","",ctx.useOriginal(item) ? "Machine translation" : "Original headline"),alt,
      note("Verify translated names and meaning against the original."));
  }
  if (item.revisions.length) body.append(make("strong","","Previous headlines"));
  for (const revision of item.revisions) {
    const title = note(revision.title);
    title.dir = "auto";
    title.lang = item.original_language || item.language;
    body.append(make("time","","Observed " + fullDate(revision.observed_at)),title);
  }
  const status = {ok:"Available at check",curated:"Editorial selection",stale:"Cached at check",unavailable:"Unavailable at check"};
  body.append(note([status[item.status],"Checked " + fullDate(item.checked_at),item.cadence].filter(Boolean).join(" · ")),
    note(["First collected " + fullDate(item.first_seen_at),item.role,item.author,item.license].filter(Boolean).join(" · ")));
  const current = ctx.reportFor(item.id);
  if (current) {
    const open = button("Open current report","text-action",() => ctx.openStory(current,open));
    body.append(open);
  }
  if (item.country_code) body.append(link(ctx.countryName(item.country_code) + " profile","#country=" + item.country_code));
  row.append(body);
  return row;
}

export function historyPage(root,ctx,data,filters) {
  heading(root,"Headline history","Up to 30 days of publications from editions collected since "
    + fullDate(data.first_edition_at.slice(0,10)) + ". Last check " + fullDate(data.checked_at) + ".");
  if (data.truncated) root.append(note("Showing the newest headlines within the archive size limit."));
  if (Date.parse(data.checked_at) < Date.parse(ctx.state.feed.checked_at)) {
    root.append(note("History has not yet caught up with the latest feed."));
  }
  const countryCodes = new Set(data.items.map(row => row.country_code).filter(Boolean));
  if (filters.country) countryCodes.add(filters.country);
  const choices = [...countryCodes].map(code => [code,ctx.countryName(code)]).sort((a,b) => a[1].localeCompare(b[1],"en"));
  const days = [...new Set(data.items.map(row => row.published_at.slice(0,10)))].sort().reverse();
  const controls = make("div","page-controls");
  function change(key,value) { filters[key] = value; filters.limit = 25; draw(); }
  controls.append(search("Search headlines or publishers",filters.term,v => change("term",v)),
    select("Publisher or issuer country",[["","All countries"],...choices],filters.country,v => {
      ctx.setArchiveCountry(v);
      change("country",v);
    }),
    select("Type",[["","All types"],["report","Reports"],["statement","Statements"]],filters.kind,v => change("kind",v)),
    select("Publication date",[["","All dates"],...days.map(day => [day,fullDate(day)])],filters.day,v => change("day",v)));
  const summary = note("");
  summary.setAttribute("role","status");
  const list = make("div","history-list");
  const more = button("Show more headlines","page-button",() => {
    const previous = filters.limit;
    filters.limit += 25;
    draw(true);
    list.querySelectorAll("summary")[previous]?.focus();
  });
  function draw(append = false) {
    const rows = searchHistory(data.items,filters);
    summary.textContent = rows.length ? rows.length + (rows.length === 1 ? " headline" : " headlines")
      + " · Select a headline to see its publication record." : "No headlines match these filters.";
    const fragment = document.createDocumentFragment();
    const offset = append ? filters.limit - 25 : 0;
    let lastDay = rows[offset - 1]?.published_at.slice(0,10);
    for (const item of rows.slice(offset,filters.limit)) {
      const day = item.published_at.slice(0,10);
      if (day !== lastDay) fragment.append(make("h2","day-label",fullDate(day)));
      lastDay = day;
      fragment.append(historicalEntry(ctx,item));
    }
    if (append) list.append(fragment);
    else list.replaceChildren(fragment);
    more.hidden = rows.length <= filters.limit;
  }
  root.append(controls,summary,list,more);
  draw();
}
