const $ = selector => document.querySelector(selector);
const make = (tag, className, text) => {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
};
const icon = name => {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS(svg.namespaceURI, "use");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
};
const channels = [
  ["Middle_East_Spectator", "Middle East Spectator"],
  ["GeoPWatch", "GeoPWatch"],
  ["Slavyangrad", "Slavyangrad"]
];
const channelLookup = new Map(channels.map(([id]) => [id.toLowerCase(), id]));
const watchKey = "intelmap.watchlist.v1";
const emptyWatch = () => ({region: [], topic: [], country_code: [], sectors: []});
const visitKey = "intelmap.lastVisit.v1";
let previousVisit = 0;
const state = {
  feed: {items: [], sources: []}, loaded: false, failed: false, pending: false, paused: false,
  following: false, mediaOnly: false, limit: 18, watch: emptyWatch(), globe: null, selectedId: "", selectedKind: "report",
  lastRendered: "", restoreFocus: null, expanded: false, returnHash: null, pauseGeneration: 0, pausedAt: 0, presentation: false
};
const quakes = {enabled:false, pending:false, failed:false, data:null, visible:[], signature:null, detailSignature:null};
const quakeWeek = 7 * 24 * 60 * 60 * 1000;
const conflicts = {enabled:true, pending:false, failed:false, data:null, visible:[], signature:null, detailSignature:null};
try {
  previousVisit = Number(localStorage.getItem(visitKey)) || 0;
  const saved = JSON.parse(localStorage.getItem(watchKey) || "{}");
  for (const key of Object.keys(state.watch)) {
    if (Array.isArray(saved[key])) state.watch[key] = saved[key].filter(v => typeof v === "string");
  }
} catch { /* Device storage can be unavailable in private browsing. */ }

function httpsUrl(input) {
  if (typeof input !== "string" || !input) return null;
  try {
    const url = new URL(input);
    return url.protocol === "https:" && !url.username && !url.password ? url : null;
  } catch { return null; }
}
function telegramPost(input) {
  const url = httpsUrl(input);
  if (!url || url.hostname !== "t.me" || url.port) return null;
  const match = /^\/([\w]+)\/([1-9]\d*)\/?$/.exec(url.pathname);
  if (!match || !channelLookup.has(match[1].toLowerCase())) return null;
  return "https://t.me/" + channelLookup.get(match[1].toLowerCase()) + "/" + match[2];
}
function externalLink(label, url, style = "") {
  const link = make("a", style, label);
  link.href = url;
  link.target = "_blank";
  link.rel = "noopener noreferrer";
  return link;
}
function button(label, className, action) {
  const node = make("button", className, label);
  node.type = "button";
  node.addEventListener("click", action);
  return node;
}
const utc = (value, options) => {
  if (!value || Number.isNaN(Date.parse(value))) return "";
  return new Intl.DateTimeFormat("en-GB", {...options, timeZone:"UTC"}).format(new Date(value));
};
function displayDate(value, full = false) {
  const dayOnly = /^\d{4}-\d{2}-\d{2}$/.test(value);
  const options = {day:full ? "numeric" : "2-digit", month:"short"};
  if (full) options.year = "numeric";
  if (!dayOnly) Object.assign(options, {hour:"2-digit", minute:"2-digit"});
  const formatted = utc(value, options);
  return formatted && full && !dayOnly ? formatted + " UTC" : formatted;
}
const fullDate = value => displayDate(value, true);
function topicName(value) {
  if (!value) return "General";
  return value.charAt(0).toUpperCase() + value.slice(1);
}
function countryName(code) {
  try { return new Intl.DisplayNames(["en"], {type:"region"}).of(code) || code; } catch { return code; }
}
function languageName(code) {
  try { return new Intl.DisplayNames(["en"], {type:"language"}).of(code) || code; } catch { return code || "Unknown"; }
}
function coverageFor(item) {
  return Array.isArray(item.coverage) ? item.coverage.filter(entry => entry && entry.url && entry.url !== item.url) : [];
}
function reportsAndCoverage(item) {
  return [item, ...coverageFor(item)];
}
function groupFor(id) {
  return state.feed.items.find(group => reportsAndCoverage(group).some(item => String(item.id) === String(id)));
}
function groupDate(item) {
  return item.coverage_updated_at || item.published_at;
}
function earthquakeId(url) {
  const link = httpsUrl(url);
  if (link?.host !== "earthquake.usgs.gov") return null;
  return /^\/earthquakes\/eventpage\/([a-zA-Z0-9_-]+)(?:\/|$)/.exec(link.pathname)?.[1] || null;
}
function citedEarthquake(report) {
  return earthquakeId(report.primary_url) || earthquakeId(report.url);
}
function values(key) {
  const labels = state.feed.items.flatMap(reportsAndCoverage).flatMap(item => item[key] || []);
  return [...new Set(labels.filter(label => typeof label === "string" && label))].sort((a,b) => a.localeCompare(b, "en"));
}
function matchesWatch(item) {
  return reportsAndCoverage(item).some(report =>
    Object.entries(state.watch).some(([key, saved]) => {
      const labels = Array.isArray(report[key]) ? report[key] : [report[key]];
      return labels.some(label => saved.includes(label));
    })
  );
}
const sectorPatterns = {
  Finance:/\b(bank(s|ing)?|monetary|inflation|interest rates?|financial)\b/i,
  Energy:/\b(energy|electricity|crude oil|natural gas|petroleum)\b/i,
  Agriculture:/\b(agricultur\w*|farming|crops?|livestock)\b/i,
  Technology:/\b(semiconductors?|software|computing|artificial intelligence)\b/i,
  Transport:/\b(transport(ation)?|shipping|railways?|aviation|airlines?)\b/i,
  Health:/\b(health(care)?|medical|hospitals?|pharmaceuticals?)\b/i,
  Construction:/\b(construction|housing|real estate)\b/i
};
function reportSectors(item) {
  const text = [item.title,item.summary].filter(Boolean).join(" ");
  return new Set([...(item.sectors || []),...Object.entries(sectorPatterns).filter(([,pattern]) => pattern.test(text)).map(([name]) => name)]);
}
function setOptions(select, first, entries) {
  const current = select.value;
  select.replaceChildren(new Option(first,""), ...entries.map(([value,label]) => new Option(label,value)));
  if ([...select.options].some(option => option.value === current)) select.value = current;
}
const watchSize = () => Object.values(state.watch).reduce((n,values) => n+values.length, 0);
function refreshWatchButton() {
  $("#watch-count").textContent = String(watchSize());
  $("#watch-count").hidden = !watchSize();
  $("#watch-filter").setAttribute("aria-pressed", String(state.following));
}
function filterRows() {
  const term = $("#search").value.trim().toLocaleLowerCase("en");
  const region = $("#region-filter").value, topic = $("#topic-filter").value, source = $("#source-filter").value;
  const sector = $("#sector-filter").value;
  const country = $("#country-filter").value, language = $("#language-filter").value;
  const days = Number($("#date-filter").value) || 0;
  const cutoff = days ? Date.now() - days * 86400000 : 0;
  return state.feed.items.filter(item =>
    (!region || reportsAndCoverage(item).some(entry => entry.region === region))
    && (!topic || reportsAndCoverage(item).some(entry => entry.topic === topic))
    && (!source || reportsAndCoverage(item).some(entry => entry.source_id === source))
    && (!sector || reportsAndCoverage(item).some(entry => reportSectors(entry).has(sector)))
    && (!country || reportsAndCoverage(item).some(entry => entry.country_code === country))
    && (!language || reportsAndCoverage(item).some(entry => (entry.original_language || entry.language || "en") === language))
    && (!cutoff || reportsAndCoverage(item).some(entry => Date.parse(entry.published_at) >= cutoff))
    && (!state.mediaOnly || reportsAndCoverage(item).some(entry => entry.media?.length || entry.media_links?.length))
    && (!state.following || matchesWatch(item))
    && (!term || reportsAndCoverage(item).some(entry => [entry.title,entry.original_title,entry.summary,entry.source_name,entry.location_label,entry.region,entry.topic,...(entry.sectors || [])].filter(Boolean).join(" ").toLocaleLowerCase("en").includes(term)))
  );
}
function clearFilters() {
  $("#search").value = "";
  for (const field of ["region","topic","source","sector","country","language","date"]) $("#" + field + "-filter").value = "";
  state.following = false;
  state.mediaOnly = false;
  $("#media-filter").setAttribute("aria-pressed","false");
  changedFilters();
}
function changedFilters() {
  state.limit = 18;
  $("#wire-body").scrollTop = 0;
  refreshWatchButton();
  renderWire();
}
function storyMeta(item) {
  const node = make("span","report-meta");
  const time = make("time", "", displayDate(item.published_at) || "Time unavailable");
  if (item.published_at) {
    time.dateTime = item.published_at;
    time.title = (item.time_basis === "source_updated" ? "Source updated " : "Published ") + fullDate(item.published_at);
  }
  node.append(time,make("i","dot-sep"),make("span","",topicName(item.topic)));
  return node;
}
function renderStory(item) {
  const li = make("li","report");
  const read = button(null, "story-button", () => openStory(item,read));
  const title = make("span","story-title",item.title || "Untitled report");
  const byline = make("span","byline",item.source_name || "Source");
  const allMedia = reportsAndCoverage(item).flatMap(entry => [...(entry.media || []), ...(entry.media_links || [])]);
  const medium = allMedia.length ? (allMedia.some(m => m.kind === "video") ? "Video" : allMedia.some(m => m.kind === "image") ? "Image" : "Media") : telegramPost(item.embed_url) ? "Post" : "";
  if (medium) byline.append(make("span","media-badge",medium));
  if (item.translated) byline.append(make("span","translation-badge",`MT · ${languageName(item.original_language || item.language)}`));
  else if (item.language && item.language !== "en") byline.append(make("span","translation-badge",`Original · ${languageName(item.language)}`));
  if (previousVisit && matchesWatch(item) && reportsAndCoverage(item).some(entry => Date.parse(entry.first_seen_at || entry.published_at) > previousVisit)) {
    byline.append(make("span","new-report","New since last visit"));
  }
  const count = coverageFor(item).length;
  if (count) byline.append(make("span","coverage-count","+" + count + (count === 1 ? " report" : " reports")));
  const meta = storyMeta(item);
  if (count && groupDate(item) !== item.published_at) {
    const time = meta.querySelector("time");
    time.textContent = "Coverage updated " + displayDate(groupDate(item));
    time.dateTime = groupDate(item);
    time.title = fullDate(groupDate(item));
  }
  read.append(meta,title,byline);
  li.append(read);
  return li;
}
function renderWire() {
  const rows = filterRows();
  const hasFilters = ["#region-filter","#topic-filter","#source-filter","#sector-filter","#country-filter","#language-filter","#date-filter","#search"].some(s => $(s).value) || state.following || state.mediaOnly;
  $("#clear-filter").hidden = !hasFilters;
  $("#reports").replaceChildren(...rows.slice(0,state.limit).map(renderStory));
  const empty = $("#empty-state");
  empty.replaceChildren();
  empty.hidden = !!rows.length;
  if (!rows.length) {
    const title = hasFilters ? "No matching reports" : state.failed ? "The feed is unavailable" : state.loaded ? "No reports yet" : "Loading reports…";
    const body = hasFilters ? "Try another search or clear your filters." : state.failed ? "The latest snapshot could not be loaded." : state.loaded ? "Reports will appear here when sources publish and the next update arrives." : "";
    empty.append(make("h3","",title));
    if (body) empty.append(make("p","",body));
    if (hasFilters) empty.append(button("Clear filters","secondary",clearFilters));
    else if (state.failed) empty.append(button("Try again","secondary",() => loadFeed()));
  }
  $("#more").hidden = rows.length <= state.limit;
  $("#result-count").textContent = rows.length + (rows.length === 1 ? " report" : " reports");
  const mapped = rows.filter(it => typeof it.latitude === "number" && typeof it.longitude === "number");
  $("#mapped-count").textContent = mapped.length + " of " + rows.length;
  state.globe?.setStories(mapped);
}
function renderDirectory() {
  const list = [...state.feed.sources];
  const latestBySource = new Map();
  for (const item of state.feed.items.flatMap(reportsAndCoverage)) {
    for (const id of [item.source_id,...(item.edition_ids || [])]) {
      const current = latestBySource.get(id);
      if (!current || Date.parse(item.published_at) > Date.parse(current)) latestBySource.set(id,item.published_at);
    }
  }
  list.push({id:"ucdp-candidate",name:"UCDP Candidate Events",url:conflicts.data?.source_url || "https://ucdp.uu.se/downloads/",
    kind:"official",status:conflicts.failed && conflicts.data?.release_version ? "stale" : conflicts.data?.status || "directory",checked_at:conflicts.data?.checked_at,
    updated_at:conflicts.data?.updated_at,release_version:conflicts.data?.release_version,
    coverage_to:conflicts.data?.coverage_to});
  for (const [id,name] of channels) {
    const url = "https://t.me/" + id;
    if (!list.some(s => s.url?.replace(/\/$/,"").toLowerCase() === url.toLowerCase())) list.push({id,name,url,kind:"telegram",status:"directory"});
  }
  const valid = list.filter(s => httpsUrl(s.url));
  const names = {official:"Official source",publisher:"Publisher",telegram:"Telegram channel"};
  $("#source-list").replaceChildren(...valid.map(source => {
    const link = externalLink(null,httpsUrl(source.url).href,"source-card");
    link.dataset.kind = source.kind;
    const short = (source.name || source.id).split(/[\s_-]+/).slice(0,2).map(w => w[0]).join("").toUpperCase();
    const mark = make("span","source-monogram",short);
    mark.setAttribute("aria-hidden","true");
    const info = make("span","source-info");
    const label = source.id === "ucdp-candidate" ? "Official dataset · CC BY 4.0"
      : [names[source.kind] || "Source",source.language ? languageName(source.language) + " feed" : ""].filter(Boolean).join(" · ");
    let freshness;
    if (source.id === "ucdp-candidate" && source.release_version) {
      const stateLabel = source.status === "stale" ? "cached" : "checked";
      const checked = source.checked_at ? ` · ${stateLabel} ${fullDate(source.checked_at)}` : "";
      freshness = `Candidate ${source.release_version} · through ${source.coverage_to ? fullDate(source.coverage_to) : "no dated events"}${checked}`;
    } else if (source.status === "curated") {
      freshness = "Manually curated · not auto-monitored";
    } else if (source.status === "ok") {
      const latest = source.latest_item_at || latestBySource.get(source.id);
      const latestLabel = latest ? `Latest item ${fullDate(latest)}` : "Latest item time unavailable";
      const checked = source.checked_at ? ` · checked ${fullDate(source.checked_at)}` : "";
      freshness = latestLabel + checked;
    } else if (source.status === "stale") {
      const latest = source.latest_item_at || latestBySource.get(source.id);
      const lastSuccess = source.updated_at ? `last successful check ${fullDate(source.updated_at)}` : "refresh failed";
      freshness = `Saved · latest item ${latest ? fullDate(latest) : "time unavailable"} · ${lastSuccess}`;
    } else if (source.status === "unavailable") {
      freshness = source.checked_at ? `Unavailable · checked ${utc(source.checked_at,{day:"numeric",month:"short",hour:"2-digit",minute:"2-digit"})} UTC` : "Unavailable at last check";
    } else freshness = "Directory link · not connected";
    info.append(make("strong","",source.name || source.id),make("span","source-kind",label),
      make("span","source-freshness",freshness));
    link.dataset.status = source.status || "directory";
    link.append(mark,info,icon("ext"));
    return link;
  }));
  const unavailable = list.filter(source => source.status === "unavailable").length;
  $("#directory-count").textContent = valid.length + (valid.length === 1 ? " source" : " sources")
    + (unavailable ? ` · ${unavailable} unavailable` : "");
}
function toast(message) {
  const notice = $("#notice");
  notice.textContent = message;
  notice.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { notice.hidden = true; },3500);
}
function showWatch() {
  const options = $("#watch-options");
  options.replaceChildren();
  const headings = {region:"Regions",topic:"Topics",country_code:"Countries",sectors:"Sectors"};
  for (const [key,heading] of Object.entries(headings)) {
    const choices = [...new Set([...values(key), ...state.watch[key]])].sort((a,b) => a.localeCompare(b,"en"));
    if (!choices.length) continue;
    const group = make("fieldset");
    group.append(make("legend","",heading));
    choices.forEach(value => {
      const choice = make("label","choice");
      const input = make("input");
      input.type = "checkbox"; input.name = key; input.value = value;
      input.checked = state.watch[key].includes(value);
      choice.append(input,document.createTextNode(key === "country_code" ? countryName(value) : topicName(value)));
      group.append(choice);
    });
    options.append(group);
  }
  if (!options.children.length) options.append(make("p","dialog-intro","Watchlist options appear when reports are available."));
  $("#watch-dialog").showModal();
}
function saveWatch() {
  state.watch = emptyWatch();
  $("#watch-options").querySelectorAll("input:checked").forEach(input => state.watch[input.name].push(input.value));
  let persisted = true;
  try { localStorage.setItem(watchKey,JSON.stringify(state.watch)); } catch { persisted = false; }
  if (!watchSize()) state.following = false;
  $("#watch-dialog").close();
  changedFilters();
  toast(persisted ? "Watchlist saved on this device." : "Watchlist saved for this visit.");
}
function mediaFigure(media) {
  const url = httpsUrl(media?.url), license = httpsUrl(media?.license_url);
  if (!url || !license || !media.credit || !["video","image"].includes(media.kind)) return null;
  const figure = make("figure","detail-media");
  const file = make(media.kind === "image" ? "img" : "video");
  if (media.kind === "image") { file.alt = media.alt || ""; file.loading = "lazy"; }
  else { file.controls = true; file.preload = "none"; file.setAttribute("aria-label",media.alt || "Report video"); }
  file.referrerPolicy = "no-referrer";
  file.src = url.href;
  const caption = make("figcaption","",media.credit + " · ");
  caption.append(externalLink("License",license.href));
  figure.append(file,caption);
  return figure;
}
function mediaLinksSection(mediaLinks) {
  const items = Array.isArray(mediaLinks) ? mediaLinks.slice(0,4) : [];
  const links = items.map(media => ({media,url:httpsUrl(media?.url)})).filter(item => item.url);
  if (!links.length) return null;
  const section = make("section","media-links");
  section.append(make("h3","","Media attached by the source"));
  section.append(make("p","","These files are linked from the publisher feed. Usage terms belong to the original publisher."));
  const list = make("ul");
  for (const {media,url} of links) {
    const label = media.title || `${topicName(media.kind)} attachment`;
    const row = make("li"); row.append(externalLink(label,url.href)); list.append(row);
  }
  section.append(list);
  return section;
}
function embedSection(post) {
  const wrap = make("section","embed-wrap");
  const control = button("Load Telegram post","secondary",() => {
    const frame = make("iframe");
    frame.title = "Original public Telegram post";
    frame.src = post + "?embed=1";
    frame.referrerPolicy = "no-referrer";
    frame.setAttribute("sandbox","allow-scripts allow-same-origin allow-popups");
    wrap.replaceChildren(frame,externalLink("Open post on Telegram",post));
  });
  wrap.append(control,make("p","","Loading this post connects to Telegram."));
  return wrap;
}
function detailLink(kind, id, label) {
  const link = make("a","",label);
  link.href = "#" + kind + "=" + encodeURIComponent(id);
  return link;
}
function relatedReports(heading, reports) {
  const section = make("section","related-reports");
  section.append(make("h3","",heading));
  const list = make("ul");
  for (const report of reports) {
    const row = make("li");
    row.append(detailLink("report",report.id,report.title),make("small","",report.source_name));
    list.append(row);
  }
  section.append(list);
  return section;
}
function quakeStatus() {
  const data = quakes.data;
  if (!data) {
    if (quakes.failed) return "USGS catalogue unavailable.";
    return state.paused ? "Resume updates to load the USGS catalogue." : "Loading USGS catalogue…";
  }
  if (!data.updated_at || data.status === "unavailable") return "USGS catalogue unavailable.";
  const stale = quakes.failed || data.status === "stale" || Date.now() - Date.parse(data.updated_at) > 3600000;
  const status = stale ? "Stale catalogue · last updated" : "Catalogue updated";
  return status + " " + fullDate(data.updated_at) + ".";
}
function renderQuakes() {
  $("#quake-toggle").setAttribute("aria-pressed",String(quakes.enabled));
  $("#quake-panel").hidden = !quakes.enabled;
  $("#quake-legend").hidden = !quakes.enabled;
  const now = state.pausedAt || Date.now();
  const items = quakes.enabled ? (quakes.data?.items || []).filter(event => {
    const occurred = Date.parse(event.occurred_at);
    return occurred >= now - quakeWeek && occurred <= now;
  }) : [];
  $("#quake-status").textContent = ["USGS · M4.5+ · Last 7 days.",quakeStatus(),
    !items.length && quakes.data?.updated_at ? "No events in this window." : "",
    state.paused && quakes.data ? "Updates paused." : ""].filter(Boolean).join(" ");
  $("#quake-catalog").hidden = !items.length;
  $("#quake-count").textContent = "(" + items.length + ")";
  const signature = JSON.stringify(items);
  if (quakes.signature === signature) return;
  quakes.visible = items;
  quakes.signature = signature;
  $("#quake-list").replaceChildren(...items.map(event => {
    const li = make("li");
    const link = detailLink("earthquake",event.id,event.title);
    const time = make("time","",fullDate(event.occurred_at));
    time.dateTime = event.occurred_at;
    li.append(link,time);
    return li;
  }));
  state.globe?.setEarthquakes(items);
}
async function loadEarthquakes() {
  if (!quakes.enabled || quakes.pending || state.paused) return;
  quakes.pending = true;
  const generation = state.pauseGeneration;
  try {
    const response = await fetch("./data/earthquakes.json",{cache:"no-store",signal:AbortSignal.timeout(18000)});
    if (!response.ok) throw Error("Catalogue unavailable");
    const data = await response.json();
    if (!Array.isArray(data.items) || !["ok","stale","unavailable"].includes(data.status)) throw Error("Invalid catalogue");
    if (generation !== state.pauseGeneration) return;
    quakes.failed = data.status === "unavailable";
    if (!quakes.failed || !quakes.data?.updated_at) quakes.data = data;
  } catch {
    if (generation === state.pauseGeneration) quakes.failed = true;
  } finally {
    quakes.pending = false;
    if (generation !== state.pauseGeneration && !state.paused) {
      loadEarthquakes();
    } else if (quakes.enabled) {
      renderQuakes();
      if (location.hash.startsWith("#earthquake=")) handleHash();
    }
  }
}
function enableQuakes(enabled) {
  quakes.enabled = enabled;
  renderQuakes();
  if (enabled) loadEarthquakes();
}
function conflictStatus() {
  const data = conflicts.data;
  if (!data) {
    if (conflicts.failed) return "UCDP conflict catalogue unavailable.";
    return state.paused ? "Resume updates to load UCDP events." : "Loading UCDP event snapshot…";
  }
  if (!data.release_version || data.status === "unavailable") return "UCDP conflict catalogue unavailable.";
  const stale = conflicts.failed || data.status === "stale";
  const checked = data.checked_at ? fullDate(data.checked_at) : "check time unavailable";
  const records = data.coverage_from && data.coverage_to
    ? fullDate(data.coverage_from) + "–" + fullDate(data.coverage_to) : "no dated events in window";
  return `UCDP Candidate ${data.release_version} · event dates ${records} · ${stale ? "cached" : "checked"} ${checked}.`;
}
function renderConflicts() {
  $("#conflict-toggle").setAttribute("aria-pressed",String(conflicts.enabled));
  $("#conflict-panel").hidden = !conflicts.enabled;
  $("#conflict-legend").hidden = !conflicts.enabled;
  const items = conflicts.enabled ? (conflicts.data?.items || []) : [];
  $("#conflict-status").textContent = [conflictStatus(),
    conflicts.enabled && conflicts.data?.status === "ok" && !items.length ? "No mapped events in the current 180-day window." : "",
    state.paused && conflicts.data ? "Automatic refresh paused." : ""].filter(Boolean).join(" ");
  $("#conflict-count").textContent = items.length > 180
    ? `(latest 180 of ${items.length.toLocaleString("en")})` : `(${items.length})`;
  $("#conflict-catalog").hidden = !items.length;
  $("#conflict-summary").replaceChildren();
  if (conflicts.enabled && conflicts.data) {
    $("#conflict-summary").append(make("span","",items.length.toLocaleString("en") + " geocoded events"),
      make("span","",conflicts.data.window_days + " DAY WINDOW"));
  }
  const signature = JSON.stringify(items);
  if (conflicts.signature !== signature) {
    conflicts.visible = items;
    conflicts.signature = signature;
    $("#conflict-list").replaceChildren(...items.slice(0,180).map(event => {
      const li = make("li");
      const label = [event.country,event.where_description || event.admin1,event.type_label].filter(Boolean).join(" · ");
      const link = detailLink("conflict",event.id,label || event.conflict_name);
      const time = make("time","",event.date_end === event.date_start ? fullDate(event.date_end) : fullDate(event.date_start) + " – " + fullDate(event.date_end));
      time.dateTime = event.date_end;
      li.append(link,time);
      return li;
    }));
    state.globe?.setConflicts(items);
  }
}
async function loadConflicts() {
  if (!conflicts.enabled || conflicts.pending || state.paused) return;
  conflicts.pending = true;
  const generation = state.pauseGeneration;
  try {
    const response = await fetch("./data/conflicts.json",{cache:"no-store",signal:AbortSignal.timeout(25000)});
    if (!response.ok) throw Error("UCDP snapshot unavailable");
    const data = await response.json();
    if (data.source_id !== "ucdp-candidate" || !Array.isArray(data.items)
        || !["ok","stale","unavailable"].includes(data.status)) throw Error("Invalid UCDP snapshot");
    if (generation !== state.pauseGeneration) return;
    conflicts.failed = data.status === "unavailable";
    if (!conflicts.failed || !conflicts.data?.release_version) conflicts.data = data;
  } catch {
    if (generation === state.pauseGeneration) conflicts.failed = true;
  } finally {
    conflicts.pending = false;
    if (generation !== state.pauseGeneration && !state.paused) {
      loadConflicts();
    } else if (conflicts.enabled) {
      renderConflicts();
      renderDirectory();
      if (location.hash.startsWith("#conflict=")) handleHash();
    }
  }
}
function enableConflicts(enabled) {
  conflicts.enabled = enabled;
  renderConflicts();
  if (enabled) loadConflicts();
}
function showDetail(kind, item, trigger, updateUrl) {
  const dialog = $("#detail-dialog");
  if (!dialog.open) {
    state.restoreFocus = trigger || document.activeElement;
    state.returnHash = /^(#report=|#earthquake=|#conflict=)/.test(location.hash) ? "" : location.hash;
  }
  state.selectedId = String(item.id);
  state.selectedKind = kind;
  const hash = "#" + kind + "=" + encodeURIComponent(item.id);
  if (updateUrl && location.hash !== hash) history.pushState(null,"",hash);
  if (!dialog.open) dialog.showModal();
  else if (!dialog.contains(document.activeElement)) dialog.querySelector(".close").focus();
  dialog.scrollTop = 0;
}
function openEarthquake(event, trigger, updateUrl = true) {
  if (!event) return;
  const reports = state.feed.items.flatMap(reportsAndCoverage).filter(report => citedEarthquake(report) === event.id);
  const status = quakeStatus();
  const signature = JSON.stringify([event,status,reports.map(report => [report.id,report.title,report.source_name])]);
  if (!updateUrl && $("#detail-dialog").open && signature === quakes.detailSignature) return;
  quakes.detailSignature = signature;
  $("#detail-kind").textContent = "USGS earthquake";
  const content = $("#detail-content");
  delete content.dataset.missing;
  const title = make("h2","",event.title);
  title.id = "detail-title";
  const facts = make("dl","quake-facts");
  const entries = [["Occurred",fullDate(event.occurred_at)],["Magnitude",String(event.magnitude)],
    ["Depth",event.depth_km + " km"],["Epicenter",event.latitude.toFixed(2) + "°, " + event.longitude.toFixed(2) + "°"]];
  if (event.updated_at) entries.push(["USGS revision",fullDate(event.updated_at)]);
  for (const [label,value] of entries) facts.append(make("dt","",label),make("dd","",value));
  content.replaceChildren(title,facts,make("p","detail-byline",status));
  const links = make("div","dialog-actions");
  if (earthquakeId(event.url) === event.id) links.append(externalLink("Open USGS event",event.url,"primary"));
  content.append(links);
  if (reports.length) content.append(relatedReports("Reports citing this USGS event",reports));
  state.globe?.selectEarthquake(event.id,{center:true});
  showDetail("earthquake",event,trigger,updateUrl);
}
function openConflict(event, trigger, updateUrl = true) {
  if (!event) return;
  const signature = JSON.stringify([event,conflicts.data?.release_version,conflictStatus()]);
  if (!updateUrl && $("#detail-dialog").open && signature === conflicts.detailSignature) return;
  conflicts.detailSignature = signature;
  $("#detail-kind").textContent = "UCDP Candidate event";
  const content = $("#detail-content");
  delete content.dataset.missing;
  const place = [event.where_description,event.admin1,event.country].filter(Boolean).join(" · ");
  const title = make("h2","",event.conflict_name || event.type_label || "Organized violence event");
  title.id = "detail-title";
  const facts = make("dl","quake-facts conflict-facts");
  const date = event.date_start === event.date_end ? fullDate(event.date_end) : fullDate(event.date_start) + " – " + fullDate(event.date_end);
  const deaths = event.fatalities_best == null ? "Not reported" : event.fatalities_best.toLocaleString("en");
  const range = event.fatalities_low == null || event.fatalities_high == null
    ? "Not reported" : event.fatalities_low.toLocaleString("en") + "–" + event.fatalities_high.toLocaleString("en");
  const datePrecision = {1:"Exact date",2:"Approx. 2–6 day range",3:"Week-level range",4:"Approx. 8–30 days or month only",5:">1 month to one year"};
  const locationPrecision = {1:"Exact location",2:"Within approx. 25 km of coded point",3:"Second-level administrative area",4:"First-level administrative area",
    5:"Broader area or linear feature",6:"Country-level location",7:"International waters or airspace"};
  const entries = [["UCDP event ID",String(event.id)],["Event date range",date],["Date precision",datePrecision[event.date_precision] || "Not reported"],
    ["Classification",event.type_label || "Organized violence"],["Location",place || "Location not specified"],
    ["Location precision",locationPrecision[event.location_precision] || "Not reported"],
    ["Fatality estimate · best",deaths],["Fatality estimate · range",range],
    ["Parties",[event.side_a,event.side_b].filter(Boolean).join(" · ") || "Not reported"],
    ["Coded point",event.latitude.toFixed(3) + "°, " + event.longitude.toFixed(3) + "°"]];
  if (event.source_count != null) entries.push(["Coded sources",String(event.source_count)]);
  if (event.source_original) entries.push(["Source attribution in report",event.source_original]);
  for (const [label,value] of entries) facts.append(make("dt","",label),make("dd","",value));
  const version = conflicts.data?.release_version || "unknown";
  const note = make("p","detail-byline",`UCDP Candidate Events · release ${version}. Candidate coding and fatality estimates may be revised; the coded point can represent an area rather than an exact incident location.`);
  const references = Array.isArray(event.source_references)
    ? event.source_references.filter(value => typeof value === "string" && value.trim())
    : String(event.source_references || "").split(/\s*(?:\/{3,}|"\s*;\s*")\s*/).map(value => value.trim().replace(/^"|"$/g, "")).filter(Boolean);
  const referenceSection = make("section","conflict-references");
  if (references.length) {
    referenceSection.append(make("h3","","UCDP source references"));
    const list = make("ul");
    for (const reference of references.slice(0,5)) list.append(make("li","",reference));
    if (references.length > 5) list.append(make("li","","Additional coded references are omitted from this view."));
    referenceSection.append(list,make("p","","References are transcribed from UCDP's event record; they may not include direct article links."));
  }
  content.replaceChildren(title,facts,note,...(references.length ? [referenceSection] : []));
  const links = make("div","dialog-actions");
  const source = httpsUrl(conflicts.data?.release_url);
  if (source) links.append(externalLink("Open monthly UCDP file",source.href,"primary"));
  const catalogue = httpsUrl("https://ucdp.uu.se/downloads/");
  links.append(externalLink("UCDP dataset and codebook",catalogue.href,"secondary"));
  links.append(externalLink("Candidate dataset citation","https://doi.org/10.1177/2053168020935257","secondary"));
  content.append(links);
  state.globe?.selectConflict(event.id,{center:true});
  showDetail("conflict",event,trigger,updateUrl);
}
function refreshStatus() {
  let message;
  let freshness = "pending";
  const checked = state.feed.checked_at;
  if (state.paused) { message = "Automatic updates paused"; freshness = "paused"; }
  else if (state.failed) { message = state.loaded ? "Refresh failed · showing last snapshot" : "Unable to reach feed"; freshness = "error"; }
  else if (checked && Number.isFinite(Date.parse(checked))) {
    const age = Math.floor((Date.now() - Date.parse(checked)) / 60000);
    const label = age > 45 ? "Last checked " + utc(checked,{day:"numeric",month:"short",hour:"2-digit",minute:"2-digit"}) + " UTC" : age <= 0 ? "Checked just now" : "Checked " + age + " min ago";
    const stale = state.feed.sources.filter(source => source.status === "stale").length;
    const unavailable = state.feed.sources.filter(source => source.status === "unavailable").length;
    const gaps = [];
    if (stale) gaps.push(stale + (stale === 1 ? " stale source" : " stale sources"));
    if (unavailable) gaps.push(unavailable + " unavailable");
    message = [label,...gaps].join(" · ");
    freshness = age > 45 || stale || unavailable ? "stale" : "current";
  } else message = state.loaded ? "Feed check time unavailable" : "Checking feed…";
  $("#refresh-status").textContent = message;
  $("#refresh-status").dataset.state = freshness;
  $("#edition-date").textContent = utc(new Date().toISOString(),{weekday:"long",day:"numeric",month:"long",year:"numeric"});
}
async function shareReport(item, area) {
  const url = new URL(location.href);
  url.hash = "report=" + encodeURIComponent(item.id);
  try {
    await navigator.clipboard.writeText(url.href);
    area.querySelector(".share-feedback")?.remove();
    const feedback = make("p","detail-byline share-feedback","Report link copied.");
    feedback.setAttribute("role","status"); area.append(feedback);
  } catch {
    let input = area.querySelector(".manual-share");
    if (!input) {
      input = make("input","manual-share");
      input.readOnly = true; input.setAttribute("aria-label","Copy this report link");
      area.append(input);
    }
    input.value = url.href; input.focus(); input.select();
  }
}
function openStory(item, trigger, updateUrl = true) {
  if (!item) return;
  quakes.detailSignature = null;
  $("#detail-kind").textContent = "Source report";
  const group = groupFor(item.id) || item;
  const content = $("#detail-content");
  delete content.dataset.missing;
  const title = make("h2","",item.title || "Untitled report");
  title.id = "detail-title";
  const meta = storyMeta(item); meta.classList.add("detail-meta");
  const details = [item.source_name,item.location_label,item.translated ? `Machine-translated headline · ${languageName(item.original_language || item.language)}` : "",
    item.time_basis === "source_updated" ? "Source updated" : "Published",fullDate(item.published_at) || "Time unavailable"].filter(Boolean).join(" · ");
  content.replaceChildren(meta,title,make("p","detail-byline",details));
  if (item.translated) {
    const note = make("p","translation-note","Automatic translation covers the headline only. Check the original for names and nuance. Model: ");
    const model = typeof item.translation_model === "string" && /^Xenova\/[A-Za-z0-9-]+$/.test(item.translation_model) ? item.translation_model : "OPUS-MT";
    if (model.startsWith("Xenova/")) note.append(externalLink(model,"https://huggingface.co/" + model));
    else note.append(document.createTextNode(model));
    content.append(note);
  }
  if (item.summary) content.append(make("p","detail-summary",item.summary));
  else content.append(make("p","detail-summary",item.translated
    ? "Machine translation is limited to the headline. Open the publisher for full context."
    : "Headline only from this source. Open the publisher for full context."));
  if (item.original_title || item.original_summary) {
    const original = make("details","original");
    original.append(make("summary","",`Read original ${languageName(item.original_language || item.language)} text`));
    if (item.original_title) original.append(make("h3","",item.original_title));
    if (item.original_summary) original.append(make("p","",item.original_summary));
    content.append(original);
  }
  for (const media of (Array.isArray(item.media) ? item.media : []).slice(0,4)) {
    const figure = mediaFigure(media); if (figure) content.append(figure);
  }
  const mediaLinks = mediaLinksSection(item.media_links);
  if (mediaLinks) content.append(mediaLinks);
  const actions = make("div","dialog-actions");
  const source = httpsUrl(item.url);
  if (source) {
    const read = externalLink("Read original source",source.href,"primary");
    read.append(icon("ext")); actions.append(read);
  }
  const primary = httpsUrl(item.primary_url);
  if (primary && primary.href !== source?.href) actions.append(externalLink("Read primary source",primary.href,"secondary"));
  const eventId = citedEarthquake(item);
  if (eventId) actions.append(detailLink("earthquake",eventId,"View earthquake in catalogue"));
  const share = button("Copy report link","secondary",() => shareReport(item,content));
  share.prepend(icon("share")); actions.append(share);
  content.append(actions);
  const post = telegramPost(item.embed_url);
  if (post && item.kind === "telegram") content.append(embedSection(post));
  const related = reportsAndCoverage(group).filter(other => other.id !== item.id);
  if (related.length) content.append(relatedReports("Related coverage",related));
  state.globe?.select(group.id,{center:true});
  showDetail("report",item,trigger,updateUrl);
}
function missingDetail(kind, id, message) {
  const content = $("#detail-content");
  if ($("#detail-dialog").open && state.selectedId === id && content.dataset.missing === message) return;
  quakes.detailSignature = null;
  $("#detail-kind").textContent = kind === "earthquake" ? "USGS earthquake" : kind === "conflict" ? "UCDP Candidate event" : "Source report";
  const title = make("h2","",kind === "earthquake" ? "Earthquake record" : kind === "conflict" ? "Conflict event unavailable" : "Report unavailable");
  title.id = "detail-title";
  content.replaceChildren(title,make("p","detail-summary",message));
  content.dataset.missing = message;
  if (kind === "earthquake" && /^[a-zA-Z0-9_-]+$/.test(id)) {
    const actions = make("div","dialog-actions");
    actions.append(externalLink("Look up event at USGS","https://earthquake.usgs.gov/earthquakes/eventpage/" + id,"primary"));
    content.append(actions);
  }
  if (kind === "conflict") {
    const actions = make("div","dialog-actions");
    actions.append(externalLink("Open UCDP dataset","https://ucdp.uu.se/downloads/","primary"));
    content.append(actions);
  }
  showDetail(kind,{id},null,false);
}
function handleHash() {
  const match = /^#(report|earthquake|conflict)=(.+)$/.exec(location.hash);
  if (!match) {
    if ($("#detail-dialog").open) $("#detail-dialog").close();
    return;
  }
  let id;
  try { id = decodeURIComponent(match[2]); } catch { return; }
  if (match[1] === "earthquake") {
    if (!quakes.enabled) enableQuakes(true);
    const event = quakes.visible.find(event => event.id === id);
    if (event) openEarthquake(event,null,false);
    else if (!quakes.pending) missingDetail("earthquake",id,quakes.failed || !quakes.data?.updated_at ? quakeStatus() : "This event is outside the current seven-day catalogue.");
    return;
  }
  if (match[1] === "conflict") {
    if (!conflicts.enabled) enableConflicts(true);
    const event = conflicts.visible.find(event => String(event.id) === id);
    if (event) openConflict(event,null,false);
    else if (!conflicts.pending) missingDetail("conflict",id,conflicts.failed || !conflicts.data?.release_version
      ? conflictStatus() : "This event is outside the current 180-day UCDP snapshot.");
    return;
  }
  if (!state.loaded) return;
  const group = groupFor(id);
  const item = group && reportsAndCoverage(group).find(entry => String(entry.id) === id);
  if (item) openStory(item,null,false);
  else missingDetail("report",id,"This report is no longer in the current feed.");
}
async function loadFeed() {
  if (state.pending) return;
  state.pending = true;
  const generation = state.pauseGeneration;
  try {
    const response = await fetch("./data/feed.json",{cache:"no-store",signal:AbortSignal.timeout(18000)});
    if (!response.ok) throw new Error("Feed unavailable");
    const feed = await response.json();
    if (generation !== state.pauseGeneration) return;
    if (!Array.isArray(feed.items) || !Array.isArray(feed.sources)) throw new Error("Invalid feed");
    const signature = JSON.stringify(feed);
    const previousSignature = state.lastRendered;
    const wasLoaded = state.loaded;
    const recovered = state.failed;
    state.failed = false; state.loaded = true;
    if (signature !== previousSignature || recovered) {
      state.feed = {...feed,items:feed.items.filter(item => item && item.id && item.title).sort((a,b) => Date.parse(groupDate(b)) - Date.parse(groupDate(a)))};
      state.lastRendered = signature;
      setOptions($("#region-filter"),"All regions",values("region").map(v => [v,topicName(v)]));
      setOptions($("#topic-filter"),"All topics",values("topic").map(v => [v,topicName(v)]));
      const reports = state.feed.items.flatMap(reportsAndCoverage);
      const sectors = [...new Set(reports.flatMap(report => [...reportSectors(report)]))].sort((a,b) => a.localeCompare(b,"en"));
      setOptions($("#sector-filter"),"All sectors",sectors.map(v => [v,topicName(v)]));
      const sources = new Map(reports.map(item => [item.source_id,item.source_name]));
      setOptions($("#source-filter"),"All sources",values("source_id").map(id => [id,sources.get(id) || id]));
      setOptions($("#country-filter"),"All source countries",values("country_code").map(code => [code,countryName(code)]));
      const languages = [...new Set(reports.map(item => item.original_language || item.language || "en"))]
        .sort((a,b) => languageName(a).localeCompare(languageName(b),"en"));
      setOptions($("#language-filter"),"All languages",languages.map(code => [code,languageName(code)]));
      renderDirectory(); renderWire();
    }
    const seenThrough = Math.min(Date.parse(feed.checked_at),Date.now());
    if (Number.isFinite(seenThrough)) {
      try {
        if (seenThrough > Number(localStorage.getItem(visitKey))) localStorage.setItem(visitKey,String(seenThrough));
      } catch { /* Private browsing can disable storage. */ }
    }
    if (!wasLoaded || (location.hash.startsWith("#earthquake=") && signature !== previousSignature)) handleHash();
  } catch {
    if (generation !== state.pauseGeneration) return;
    state.failed = true;
    if (!state.loaded) renderWire();
  } finally {
    state.pending = false; refreshStatus();
    if (generation !== state.pauseGeneration && !state.paused) loadFeed();
  }
}
function togglePause() {
  state.paused = !state.paused;
  state.pausedAt = state.paused ? Date.now() : 0;
  state.pauseGeneration += 1;
  const pause = $("#pause");
  pause.setAttribute("aria-pressed",String(state.paused));
  pause.querySelector("span").textContent = state.paused ? "Resume" : "Pause";
  pause.title = state.paused ? "Resume automatic feed updates" : "Pause automatic feed updates";
  pause.querySelector("use").setAttribute("href",state.paused ? "#i-play" : "#i-pause");
  refreshStatus();
  renderQuakes();
  renderConflicts();
  if (!state.paused) refreshData();
}
function setExpanded(value) {
  state.expanded = !!value;
  $(".map-stage").classList.toggle("expanded",state.expanded);
  document.body.style.overflow = state.expanded ? "hidden" : "";
  $("#present").setAttribute("aria-pressed",String(state.expanded));
  $("#present").setAttribute("aria-label",state.expanded ? "Exit expanded globe" : "Expand globe");
  $("#present").title = $("#present").getAttribute("aria-label");
}
async function toggleExpanded() {
  const stage = $(".map-stage");
  if (document.fullscreenElement) { await document.exitFullscreen(); return; }
  if (state.expanded) { setExpanded(false); return; }
  if (stage.requestFullscreen) {
    try { await stage.requestFullscreen(); return; } catch { /* Embedded views may disable fullscreen. */ }
  }
  setExpanded(true);
}
for (const name of ["region","topic","sector","source","country","language","date"]) $("#" + name + "-filter").addEventListener("change",changedFilters);
$("#search").addEventListener("input",changedFilters);
$("#clear-filter").addEventListener("click",clearFilters);
$("#watch-open").addEventListener("click",showWatch);
$("#save-watch").addEventListener("click",saveWatch);
$("#watch-filter").addEventListener("click",() => {
  if (!watchSize()) { showWatch(); return; }
  state.following = !state.following; changedFilters();
});
$("#more").addEventListener("click",() => { state.limit += 18; renderWire(); });
$("#pause").addEventListener("click",togglePause);
$("#quake-toggle").addEventListener("click",() => enableQuakes(!quakes.enabled));
$("#conflict-toggle").addEventListener("click",() => enableConflicts(!conflicts.enabled));
$("#media-filter").addEventListener("click",() => {
  state.mediaOnly = !state.mediaOnly;
  $("#media-filter").setAttribute("aria-pressed",String(state.mediaOnly));
  changedFilters();
});
$("#present").addEventListener("click",toggleExpanded);
const themeKey = "intelmap.theme.v1";
function applyTheme(theme) {
  const value = theme === "light" ? "light" : "dark";
  document.documentElement.dataset.theme = value;
  const next = value === "dark" ? "light" : "dark";
  const toggle = $("#theme-toggle");
  toggle.setAttribute("aria-label",`Switch to ${next} theme`);
  toggle.title = `Switch to ${next} theme`;
  toggle.querySelector("use").setAttribute("href",value === "dark" ? "#i-sun" : "#i-moon");
  document.querySelector('meta[name="theme-color"]').content = value === "dark" ? "#080d12" : "#f2f5f5";
  try { localStorage.setItem(themeKey,value); } catch { /* Theme remains selected for this visit. */ }
}
let initialTheme = "dark";
try { if (localStorage.getItem(themeKey) === "light") initialTheme = "light"; } catch { /* Storage may be disabled. */ }
applyTheme(initialTheme);
$("#theme-toggle").addEventListener("click",() => applyTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark"));
function togglePresentation() {
  state.presentation = !state.presentation;
  document.body.classList.toggle("presentation",state.presentation);
  $("#presentation-mode").setAttribute("aria-pressed",String(state.presentation));
  $("#presentation-mode span").textContent = state.presentation ? "Exit presentation" : "Presentation mode";
  if (state.presentation) window.scrollTo(0,0);
}
$("#presentation-mode").addEventListener("click",togglePresentation);
window.addEventListener("keydown", e => {
  if (e.key === "Escape" && state.presentation && !state.expanded && !document.querySelector("dialog[open]")) togglePresentation();
});
document.addEventListener("fullscreenchange",() => setExpanded(!!document.fullscreenElement));
window.addEventListener("keydown",e => { if (e.key === "Escape" && state.expanded && !document.fullscreenElement && !$("#detail-dialog").open) setExpanded(false); });
$("#zoom-in").addEventListener("click",() => state.globe?.zoomBy(1.2));
$("#zoom-out").addEventListener("click",() => state.globe?.zoomBy(1/1.2));
$("#globe-reset").addEventListener("click",() => state.globe?.reset());
for (const dialog of document.querySelectorAll("dialog")) {
  dialog.querySelector(".close").addEventListener("click",() => dialog.close());
  dialog.addEventListener("click",event => {
    if (event.target !== dialog) return;
    const rect = dialog.getBoundingClientRect();
    if (event.clientX < rect.left || event.clientX > rect.right || event.clientY < rect.top || event.clientY > rect.bottom) dialog.close();
  });
}
$("#detail-dialog").addEventListener("close",() => {
  $("#detail-content").replaceChildren();
  if (/^#(report|earthquake|conflict)=/.test(location.hash)) history.replaceState(null,"",location.pathname + location.search + (state.returnHash || ""));
  state.returnHash = null;
  if (state.restoreFocus?.isConnected) state.restoreFocus.focus({preventScroll:true});
});
function refreshData() {
  loadFeed();
  if (quakes.enabled) loadEarthquakes();
  if (conflicts.enabled) loadConflicts();
}
window.addEventListener("hashchange",handleHash);
document.addEventListener("visibilitychange",() => { if (!document.hidden && !state.paused) refreshData(); });
refreshWatchButton(); renderConflicts(); renderDirectory(); refreshStatus();
if (location.hash.startsWith("#earthquake=")) handleHash();
if (location.hash.startsWith("#conflict=")) handleHash();
refreshData();
setInterval(() => { refreshStatus(); if (!state.paused && !document.hidden) refreshData(); },60000);
import("./globe.js").then(({createGlobe}) => {
  state.globe = createGlobe($("#globe"),{
    onSelect:id => openStory(groupFor(id),$("#globe canvas")),
    onEarthquakeSelect:id => openEarthquake(quakes.visible.find(event => event.id === id),$("#globe canvas")),
    onConflictSelect:id => openConflict(conflicts.visible.find(event => String(event.id) === String(id)),$("#globe canvas"))
  });
  renderWire();
  state.globe.setEarthquakes(quakes.visible);
  state.globe.setConflicts(conflicts.visible);
  if (state.selectedKind === "earthquake") state.globe.selectEarthquake(state.selectedId,{center:true});
  else if (state.selectedKind === "conflict") state.globe.selectConflict(state.selectedId,{center:true});
  else if (state.selectedId) state.globe.select(groupFor(state.selectedId)?.id,{center:true});
}).catch(() => {
  const message = make("p","globe-error","Globe unavailable. Explore the same coverage in Latest reports.");
  $("#globe").append(message);
  for (const ctl of ["#zoom-in","#zoom-out","#globe-reset"]) $(ctl).disabled = true;
});
