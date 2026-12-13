import {make,button,fullDate} from "./dom.js";
import {normalize} from "./reporting.js";
import {panel,link,note,heading,search,select,entry,entries} from "./views.js";

const labels = {direct:"Local reports",statement:"Statements only",archive:"Archive only",empty:"No reports"};

export function directory(root,ctx,index,filters) {
  const all = [...index.values()].sort((a,b) => a.name.localeCompare(b.name,"en"));
  const regions = [...new Set(all.map(row => row.region))].sort();
  const followed = ctx.state.watch.country_code;
  heading(root,"Countries","Explore reporting by the country of the publisher or issuing authority.");
  const controls = make("div","page-controls");
  function update(key,value) { filters[key] = value; draw(); }
  controls.append(search("Find a country",filters.term,v => update("term",v)),
    select("Region",[["","All regions"],...regions.map(v => [v,v])],filters.region,v => update("region",v)),
    select("Coverage",[["","All coverage"],["following","Following"],...Object.entries(labels).filter(([key]) =>
      all.some(row => row.type === key))],filters.type,v => update("type",v)));
  const summary = note("");
  summary.setAttribute("role","status");
  const list = make("div","country-list");
  function draw() {
    const term = normalize(filters.term);
    const rows = all.filter(row => (!filters.region || row.region === filters.region)
      && (!filters.type || (filters.type === "following" ? followed.includes(row.code) : row.type === filters.type))
      && (normalize(row.name).includes(term) || normalize(row.code) === term));
    const counts = Object.keys(labels).map(key => {
      const count = rows.filter(row => row.type === key).length;
      return count && count + " " + labels[key].toLowerCase();
    });
    summary.textContent = [rows.length + " of " + all.length + " countries", ...counts].filter(Boolean).join("   ·   ");
    list.replaceChildren();
    if (!rows.length) {
      list.append(note(filters.type === "following" && !followed.length
        ? "Follow countries from their profiles to see them here." : "No countries match your filters."));
      return;
    }
    const fragment = document.createDocumentFragment();
    for (const row of rows) {
      const a = link("","#country=" + row.code,"country-card");
      const country = make("span","country-name",row.name);
      if (followed.includes(row.code)) country.append(make("span","entry-tag","Following"));
      const status = make("span","country-type",labels[row.type]);
      status.dataset.kind = row.type;
      a.append(country,make("span","entry-byline",row.region),status,
        make("time","entry-byline",row.latest ? fullDate(row.latest.slice(0,10)) : "No publication date"));
      fragment.append(a);
    }
    list.append(fragment);
  }
  root.append(controls,summary,list);
  draw();
}

export function profile(root,ctx,country) {
  const {name,code,news,statements,archive,region} = country;
  const isFollowed = ctx.state.watch.country_code.includes(code);
  const actions = heading(root,name,region + " · " + labels[country.type] + " · Publisher and issuer coverage",
    link("← All countries","#countries"));
  const follow = button(isFollowed ? "Following" : "Follow country","page-button",() => {
    ctx.toggleCountry(code);
    root.querySelector("#country-follow")?.focus({preventScroll:true});
  });
  follow.id = "country-follow";
  follow.setAttribute("aria-pressed",String(isFollowed));
  actions.append(follow);
  if (country.latest) actions.append(button("View on map","page-button",() => ctx.focusCountry(code)));
  const grid = make("div","page-grid");
  const local = panel("Local reports");
  entries(ctx,local,news,"No direct local reports are available for this edition.");
  local.append(link("Search headline history →","#history=" + code));
  const aside = make("div","page-stack");
  const official = panel("Official statements");
  entries(ctx,official,statements,"No current statements in this edition.");
  if (statements.length) official.append(note("Statements reflect the position of the issuing authority."));
  aside.append(official);
  if (archive.length) {
    const records = panel("Archive");
    for (const row of archive) records.append(entry(ctx,row,"UN General Debate"));
    aside.append(records);
  }
  const checks = panel("Coverage details");
  const sources = new Map([...news,...statements,...archive].map(item => [item.source_id,item]));
  for (const [id,item] of sources) {
    const source = ctx.state.feed.sources.find(s => s.id === id);
    checks.append(make("h3","",item.source_name));
    if (item.role) checks.append(note(item.role));
    checks.append(note([{ok:"Available",stale:"Cached",curated:"Editorial selection",unavailable:"Unavailable"}[source?.status],
      source?.checked_at && "Checked " + fullDate(source.checked_at), source?.cadence].filter(Boolean).join(" · ")));
  }
  if (!sources.size) checks.append(note("There are no records for this country in the current feed."));
  aside.append(checks);
  grid.append(local,aside);
  root.append(grid);
}
