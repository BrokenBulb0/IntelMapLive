import { $, make, icon, button, utc, displayDate, fullDate } from "./components/dom.js";
import { statement, groupDate, coverageFor, reportsAndCoverage, matchedGroups } from "./components/reporting.js";
import { createWorkspace } from "./components/workspace.js";

const watchKey = "intelmap.watchlist.v1";
const emptyWatch = () => ({region: [], topic: [], country_code: [], sectors: []});
const visitKey = "intelmap.lastVisit.v1";
const headlineKey = "intelmap.headlines.v1";
let previousVisit = 0;
const state = {
  feed: {items: [], sources: []}, loaded: false, failed: false, pending: false, paused: false,
  following: false, mediaOnly: false, view: "overview", showReportPoints: true, limit: 18, watch: emptyWatch(), globe: null, selectedId: "", selectedKind: "report",
  lastRendered: "", restoreFocus: null, expanded: false, returnHash: null, pauseGeneration: 0, pausedAt: 0, presentation: false
};
const quakes = {enabled:false, pending:false, failed:false, data:null, visible:[], signature:null, detailSignature:null};
const quakeWeek = 7 * 24 * 60 * 60 * 1000;
const conflicts = {enabled:true, pending:false, failed:false, data:null, visible:[], signature:null, detailSignature:null, lastLoad:0};
try {
  previousVisit = Number(localStorage.getItem(visitKey)) || 0;
  if (localStorage.getItem(headlineKey) === "en") $("#headline-language").value = "en";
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
const regions = new Intl.DisplayNames(["en"],{type:"region"});
function topicName(value) {
  if (!value) return "General";
  return value.charAt(0).toUpperCase() + value.slice(1);
}
function countryName(code) {
  try { return regions.of(code) || code; } catch { return code; }
}
function languageName(code) {
  try { return new Intl.DisplayNames(["en"], {type:"language"}).of(code) || code; } catch { return code || "Unknown"; }
}
function useOriginal(item) {
  return item.translated && item.original_title && $("#headline-language").value !== "en";
}
function headline(item) {
  return useOriginal(item) ? item.original_title : item.title || "Untitled report";
}
function headlineLanguage(item) {
  return useOriginal(item) ? item.original_language || item.language : item.translated ? "en" : item.language || "en";
}
function reportFor(id) {
  const group = groupFor(id);
  return group && reportsAndCoverage(group).find(entry => String(entry.id) === String(id));
}
function groupFor(id) {
  return state.feed.items.find(group => reportsAndCoverage(group).some(item => String(item.id) === String(id)));
}
function earthquakeId(url) {
  const link = httpsUrl(url);
  if (link?.host !== "earthquake.usgs.gov") return null;
  return /^\/earthquakes\/eventpage\/([a-zA-Z0-9_-]+)(?:\/|$)/.exec(link.pathname)?.[1] || null;
}
function citedEarthquake(report) {
  return earthquakeId(report.primary_url) || earthquakeId(report.url);
}
function facetValues(report,key) {
  if (key === "region") return [report.region,...(report.regions || [])].filter(Boolean);
  if (key === "topic") return [report.topic,...(report.topics || [])].filter(Boolean);
  if (key === "sectors") return [...reportSectors(report)];
  return report[key] ? [report[key]] : [];
}
function values(key) {
  const labels = state.feed.items.flatMap(reportsAndCoverage).flatMap(item => facetValues(item,key));
  return [...new Set(labels.filter(label => typeof label === "string" && label))].sort((a,b) => a.localeCompare(b, "en"));
}
function setCountryOptions() {
  const region = $("#region-filter").value;
  const reports = state.feed.items.flatMap(reportsAndCoverage);
  const codes = new Set(reports.filter(item => !region || facetValues(item,"region").includes(region))
    .map(item => item.country_code).filter(Boolean));
  const active = new Set(reports.filter(item => !item.archive).map(item => item.country_code));
  const choices = [...codes].map(code => [code,countryName(code) + (active.has(code) ? "" : " · Archive")])
    .sort((a,b) => a[1].localeCompare(b[1],"en"));
  setOptions($("#country-filter"),"All countries",choices);
}
function setView(view) {
  state.view = view;
  for (const tab of document.querySelectorAll(".wire-views button")) {
    tab.setAttribute("aria-pressed",String(tab.dataset.view === view));
  }
}
function readingView(matches) {
  const country = $("#country-filter").value;
  const note = $("#view-note");
  const profile = $("#country-profile");
  profile.hidden = !country;
  profile.href = "#country=" + country;
  profile.textContent = country ? "Explore " + countryName(country) + " →" : "";
  $("#wire-heading").textContent = country ? countryName(country) : "News desk";
  if (state.view === "statements") {
    note.textContent = "Government statements and archived UN addresses, ordered by publication date.";
    return matches.filter(statement);
  }
  if (state.view === "news") {
    note.textContent = "All matching news reports, newest first.";
    return matches.filter(item => !statement(item));
  }
  if (country) {
    const news = matches.filter(item => !statement(item)).length;
    const official = matches.length - news;
    note.textContent = matches.length && matches.every(item => item.archive)
      ? "Archive only. No current local feed is connected for this country."
      : !news && official ? "Government statement only. No matching local news reports."
      : [news + (news === 1 ? " local report" : " local reports"),
      official + (official === 1 ? " official statement" : " official statements")].join(" · ");
    return matches;
  }
  // Lead with a different country in each row. A regional publication stays regional.
  const leads = new Map();
  for (const item of matches) {
    if (statement(item)) continue;
    const key = item.country_code || item.source_id;
    if (!leads.has(key)) leads.set(key,item);
  }
  if (!leads.size) {
    note.textContent = matches.length ? "Official statements matching these filters." : "No reports match this selection.";
    return matches;
  }
  note.textContent = "One headline per country or regional source. Choose a country for more.";
  return [...leads.values()];
}
function followsReport(report) {
  return Object.entries(state.watch).some(([key,saved]) =>
    saved.length && facetValues(report,key).some(label => saved.includes(label)));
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
  return matchedGroups(state.feed.items, entry =>
    (!region || facetValues(entry,"region").includes(region))
    && (!topic || facetValues(entry,"topic").includes(topic))
    && (!source || entry.source_id === source)
    && (!sector || reportSectors(entry).has(sector))
    && (!country || entry.country_code === country)
    && (!language || (entry.original_language || entry.language || "en") === language)
    && (!cutoff || Date.parse(entry.published_at) >= cutoff)
    && (!state.mediaOnly || entry.media?.length)
    && (!state.following || followsReport(entry))
    && (!term || [entry.title,entry.original_title,entry.summary,entry.source_name,entry.location_label,...facetValues(entry,"region"),
      ...facetValues(entry,"topic"),...reportSectors(entry)].filter(Boolean).join(" ").toLocaleLowerCase("en").includes(term))
  );
}
function clearFilters(focusSearch = true) {
  $("#search").value = "";
  for (const field of ["region","topic","source","sector","country","language","date"]) $("#" + field + "-filter").value = "";
  state.following = false;
  state.mediaOnly = false;
  setView("overview");
  setCountryOptions();
  $("#media-filter").setAttribute("aria-pressed","false");
  changedFilters();
  if (focusSearch) $("#search").focus();
}
function changedFilters() {
  state.limit = 18;
  $("#wire-body").scrollTop = 0;
  refreshWatchButton();
  renderWire();
}
function storyMeta(item) {
  const node = make("span","report-meta");
  const older = item.archive || Date.now() - Date.parse(item.published_at) > 90 * 86400000;
  const time = make("time", "", displayDate(item.published_at,older) || "Time unavailable");
  if (item.published_at) {
    time.dateTime = item.published_at;
    time.title = (item.time_basis === "statement_date" ? "Statement date " : item.time_basis === "source_updated" ? "Source updated " : "Published ") + fullDate(item.published_at);
  }
  const place = item.country_code ? countryName(item.country_code) : item.region;
  node.append(make("strong","",place || "Global"),make("i","dot-sep"),time);
  if (older) node.append(make("span","archive-label","Archive"));
  return node;
}
function renderStory(item) {
  const li = make("li","report");
  const read = button(null, "story-button", () => openStory(item,read));
  const title = make("span","story-title",headline(item));
  title.lang = headlineLanguage(item);
  title.dir = "auto";
  const byline = make("span","byline",statement(item) ? "Official statement · " + item.source_name : [item.source_name,item.topic].filter(Boolean).join(" · "));
  if (item.cached) byline.append(make("span","archive-label","Cached"));
  const allMedia = reportsAndCoverage(item).flatMap(entry => entry.media || []);
  const medium = allMedia.length ? (allMedia.some(m => m.kind === "video") ? "Video" : allMedia.some(m => m.kind === "image") ? "Image" : "Media") : "";
  if (medium) byline.append(make("span","media-badge",medium));
  if (item.translated) byline.append(make("span","translation-badge",useOriginal(item)
    ? "English translation available" : "Auto-translated from " + languageName(item.original_language || item.language)));
  else if (item.language && item.language !== "en") byline.append(make("span","translation-badge",`Original · ${languageName(item.language)}`));
  if (!item.archive && previousVisit && reportsAndCoverage(item).some(entry =>
    followsReport(entry) && Date.parse(entry.first_seen_at || entry.published_at) > previousVisit)) {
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
  const matches = filterRows();
  const rows = readingView(matches);
  const hasFilters = ["#region-filter","#topic-filter","#source-filter","#sector-filter","#country-filter","#language-filter","#date-filter","#search"].some(s => $(s).value) || state.following || state.mediaOnly;
  const advancedSelects = $("#advanced-filters").querySelectorAll("select:not(#headline-language)");
  const active = [...advancedSelects].filter(select => select.value).length + Number(state.following);
  $("#advanced-count").textContent = active ? " (" + active + " active)" : "";
  $("#clear-filter").hidden = !hasFilters;
  $("#reports").replaceChildren(...rows.slice(0,state.limit).map(renderStory));
  const empty = $("#empty-state");
  empty.replaceChildren();
  empty.hidden = !!rows.length;
  if (!rows.length) {
    const title = hasFilters ? "No matching reports" : state.failed ? "The feed is unavailable" : state.loaded ? "No reports yet" : "Loading reports…";
    const anotherView = state.view !== "overview" && matches.length;
    const body = anotherView ? "Other coverage matches your selection." : hasFilters ? "Try another search or clear your filters." : state.failed ? "The latest snapshot could not be loaded." : state.loaded ? "Reports will appear here when sources publish and the next update arrives." : "";
    empty.append(make("h3","",title));
    if (body) empty.append(make("p","",body));
    if (anotherView) empty.append(button("See overview","secondary",() => {setView("overview");changedFilters();}));
    else if (hasFilters) empty.append(button("Clear filters","secondary",clearFilters));
    else if (state.failed) empty.append(button("Try again","secondary",() => loadFeed()));
  }
  $("#more").hidden = rows.length <= state.limit;
  const countLabel = state.view === "statements" ? "statement" : state.view === "overview" ? "headline" : "report";
  $("#result-count").textContent = rows.length + " " + countLabel + (rows.length === 1 ? "" : "s");
  const areaReports = state.view === "overview" && rows.some(item => !statement(item)) && !$("#country-filter").value
    ? matches.filter(item => !statement(item)) : rows;
  const allReports = areaReports.flatMap(reportsAndCoverage);
  const mapped = allReports.filter(it => typeof it.latitude === "number" && typeof it.longitude === "number");
  $("#mapped-count").textContent = state.showReportPoints
    ? `${mapped.length} of ${allReports.length} reports have a publisher area on the map.`
    : "News coverage is hidden on the map.";
  state.globe?.setStories(state.showReportPoints ? mapped.map(item => ({...item,displayTitle:headline(item)})) : []);
}
function toast(message) {
  const notice = $("#notice");
  notice.textContent = message;
  notice.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { notice.hidden = true; },3500);
}
let filterAfterWatchSave = false;
function showWatch(enableFilter = false) {
  filterAfterWatchSave = enableFilter;
  const options = $("#watch-options");
  options.replaceChildren();
  const headings = {region:"Regions",topic:"Topics",country_code:"Source countries",sectors:"Sectors"};
  for (const [key,heading] of Object.entries(headings)) {
    const label = key === "country_code" ? countryName : topicName;
    const choices = [...new Set([...values(key), ...state.watch[key]])].sort((a,b) =>
      Number(state.watch[key].includes(b)) - Number(state.watch[key].includes(a)) || label(a).localeCompare(label(b),"en"));
    if (!choices.length) continue;
    const group = make("fieldset");
    group.append(make("legend","",heading));
    let list = group;
    if (key === "country_code") {
      const search = make("input","watch-search");
      search.type = "search"; search.placeholder = "Find a country";
      search.setAttribute("aria-label","Filter countries to follow");
      list = make("div","watch-countries");
      const empty = make("p","","No matching countries.");
      empty.hidden = true;
      search.addEventListener("input",() => {
        const term = search.value.trim().toLocaleLowerCase("en");
        for (const row of list.children) row.hidden = !row.textContent.toLocaleLowerCase("en").includes(term);
        empty.hidden = !!list.querySelector(".choice:not([hidden])");
        list.scrollTop = 0;
      });
      group.append(search,list,empty);
    }
    choices.forEach(value => {
      const choice = make("label","choice");
      const input = make("input");
      input.type = "checkbox"; input.name = key; input.value = value;
      input.checked = state.watch[key].includes(value);
      choice.append(input,document.createTextNode(label(value)));
      list.append(choice);
    });
    options.append(group);
  }
  if (!options.children.length) options.append(make("p","dialog-intro","Watchlist options appear when reports are available."));
  $("#watch-dialog").showModal();
}
function saveWatch() {
  state.watch = emptyWatch();
  $("#watch-options").querySelectorAll("input:checked").forEach(input => state.watch[input.name].push(input.value));
  persistWatch();
}
function toggleCountry(code) {
  const list = state.watch.country_code;
  state.watch.country_code = list.includes(code) ? list.filter(v => v !== code) : [...list,code];
  filterAfterWatchSave = false;
  persistWatch();
}
function persistWatch() {
  let persisted = true;
  try { localStorage.setItem(watchKey,JSON.stringify(state.watch)); } catch { persisted = false; }
  state.following = watchSize() > 0 && (state.following || filterAfterWatchSave);
  if ($("#watch-dialog").open) $("#watch-dialog").close();
  changedFilters();
  workspace.refresh();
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
  const caption = make("figcaption","",media.credit);
  const terms = license.hostname === "www.nasa.gov" ? "NASA Images and Media Usage Guidelines" : "Media terms from " + license.hostname;
  caption.append(make("span","media-terms",terms));
  figure.append(file,caption);
  return figure;
}
function detailLink(kind, id, label) {
  const link = make("a","",label);
  link.href = "#" + kind + "=" + encodeURIComponent(id);
  return link;
}
function pointPicker(kind, selected, items) {
  if (!items || items.length < 2) return;
  const index = items.findIndex(item => item.id === selected.id);
  if (index < 0) return;
  const picker = make("details","point-picker");
  const noun = kind === "report" ? "reports in this area" : "events at this point";
  picker.append(make("summary","","Browse " + items.length + " " + noun));
  const list = make("ol");
  for (const item of items) {
    const row = make("li");
    const label = kind === "conflict" ? [item.where_description || item.admin1 || item.country,item.conflict_name].filter(Boolean).join(" · ") : headline(item);
    const date = kind === "conflict" ? conflictDate(item) : fullDate(item.published_at || item.occurred_at);
    const meta = [date,kind === "report" ? item.source_name : "ID " + item.id].join(" · ");
    const link = detailLink(kind,item.id,"");
    link.append(make("small","",meta),make("span","",label));
    if (item.id === selected.id) {
      link.setAttribute("aria-current","true");
      link.prepend(make("strong","","Reading now"));
    }
    link.addEventListener("click",event => {
      if (event.ctrlKey || event.metaKey || event.shiftKey || event.altKey || event.button !== 0) return;
      event.preventDefault();
      // Browsing a point should leave one entry in browser history for the dialog.
      history.replaceState(null,"",link.hash);
      if (item.id === selected.id) picker.open = false;
      else handleHash();
      $("#detail-title").focus({preventScroll:true});
    });
    row.append(link);
    list.append(row);
  }
  picker.append(list);
  $("#detail-content .record-status").after(picker);
}
function relatedReports(heading, reports) {
  const section = make("section","related-reports");
  section.append(make("h3","",heading));
  const list = make("ul");
  for (const report of reports) {
    const row = make("li");
    row.append(detailLink("report",report.id,headline(report)),make("small","",report.source_name));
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
  const latest = data.coverage_to ? "Latest event " + fullDate(data.coverage_to) : "No dated events in this release";
  return `${latest} · Release ${data.release_version} · ${stale ? "Cached edition, checked" : "Checked"} ${checked}.`;
}
const conflictPageSize = 30;
let conflictPage = 0;
function conflictDate(event) {
  return event.date_end === event.date_start ? fullDate(event.date_end) : fullDate(event.date_start) + " – " + fullDate(event.date_end);
}
function filterConflicts() {
  const normalize = value => value.normalize("NFD").replace(/\p{M}/gu,"").toLowerCase();
  const terms = normalize($("#conflict-search").value.trim()).split(/\s+/).filter(Boolean);
  const items = conflicts.enabled ? (conflicts.data?.items || []) : [];
  conflicts.visible = terms.length ? items.filter(event => {
    const text = normalize([event.id,event.country,event.region,event.admin1,event.where_description,
      event.conflict_name,event.type_label,event.side_a,event.side_b,event.date_start,event.date_end].join(" "));
    return terms.every(term => text.includes(term));
  }) : items;
  const filtered = conflicts.enabled && terms.length > 0;
  $("#clear-conflict").hidden = !filtered;
  $("#conflict-count").textContent = "(" + conflicts.visible.length.toLocaleString("en") + (filtered ? " of " + items.length.toLocaleString("en") : "") + ")";
  $("#conflict-legend").lastChild.textContent = filtered ? "Filtered events" : "Conflict events";
  state.globe?.setConflicts(conflicts.visible);
  renderConflictList();
}
function renderConflictList(focusFirst = false) {
  const matches = conflicts.visible;
  const pages = Math.ceil(matches.length / conflictPageSize);
  conflictPage = Math.max(0,Math.min(conflictPage,pages - 1));
  const start = conflictPage * conflictPageSize;
  const end = Math.min(start + conflictPageSize,matches.length);
  $("#conflict-results").textContent = matches.length
    ? (start + 1).toLocaleString("en") + "–" + end.toLocaleString("en") + " of " + matches.length.toLocaleString("en") + (matches.length === 1 ? " event" : " events")
    : "No matching events.";
  const list = $("#conflict-list");
  list.replaceChildren(...matches.slice(start,end).map(event => {
    const li = make("li");
    const label = [event.country,event.where_description || event.admin1,event.type_label].filter(Boolean).join(" · ");
    const link = detailLink("conflict",event.id,label || event.conflict_name || "Event " + event.id);
    link.addEventListener("click",click => {
      if (click.ctrlKey || click.metaKey || click.shiftKey || click.altKey || click.button !== 0) return;
      click.preventDefault();
      openConflict(event,link);
    });
    const time = make("time","",conflictDate(event));
    time.dateTime = event.date_end;
    li.append(link,time);
    return li;
  }));
  list.scrollTop = 0;
  $("#conflict-pages").hidden = pages <= 1;
  $("#conflict-previous").disabled = conflictPage === 0;
  $("#conflict-next").disabled = conflictPage + 1 >= pages;
  if (focusFirst) list.querySelector("a")?.focus();
}
$("#conflict-search").addEventListener("input",() => {
  conflictPage = 0;
  filterConflicts();
});
$("#clear-conflict").addEventListener("click",() => {
  $("#conflict-search").value = "";
  conflictPage = 0;
  filterConflicts();
  $("#conflict-search").focus();
});
$("#conflict-previous").addEventListener("click",() => {
  conflictPage--;
  renderConflictList(true);
});
$("#conflict-next").addEventListener("click",() => {
  conflictPage++;
  renderConflictList(true);
});
function renderConflicts() {
  $("#conflict-toggle").setAttribute("aria-pressed",String(conflicts.enabled));
  $("#conflict-panel").hidden = !conflicts.enabled;
  $("#conflict-legend").hidden = !conflicts.enabled;
  const items = conflicts.enabled ? (conflicts.data?.items || []) : [];
  $("#conflict-status").textContent = [conflictStatus(),
    conflicts.enabled && conflicts.data?.status === "ok" && !items.length ? "No mapped events from this release in the date window." : "",
    state.paused && conflicts.data ? "Automatic refresh paused." : ""].filter(Boolean).join(" ");
  $("#conflict-catalog").hidden = !items.length;
  const signature = JSON.stringify(items);
  if (conflicts.signature !== signature) {
    conflicts.signature = signature;
    filterConflicts();
  }
}
async function loadConflicts() {
  if (!conflicts.enabled || conflicts.pending || state.paused) return;
  conflicts.pending = true;
  const generation = state.pauseGeneration;
  try {
    const response = await fetch("./data/conflicts.json",{cache:"no-cache",signal:AbortSignal.timeout(25000)});
    if (!response.ok) throw Error("UCDP snapshot unavailable");
    const data = await response.json();
    if (data.source_id !== "ucdp-candidate" || !Array.isArray(data.items)
        || !["ok","stale","unavailable"].includes(data.status)) throw Error("Invalid UCDP snapshot");
    if (generation !== state.pauseGeneration) return;
    conflicts.failed = data.status === "unavailable";
    conflicts.lastLoad = Date.now();
    if (!conflicts.failed || !conflicts.data?.release_version) conflicts.data = data;
  } catch {
    if (generation === state.pauseGeneration) conflicts.failed = true;
  } finally {
    conflicts.pending = false;
    if (generation !== state.pauseGeneration && !state.paused) {
      loadConflicts();
    } else if (conflicts.enabled) {
      renderConflicts();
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
function globeAction() {
  return button("Show on globe","secondary",() => {
    const target = $("#globe canvas[tabindex]") || $("#coverage-globe");
    state.restoreFocus = target;
    $("#detail-dialog").close();
    target.scrollIntoView({block:"center"});
    target.focus({preventScroll:true});
  });
}
function detailHeader(place, date, heading) {
  const header = make("header","record-header");
  const context = make("p","record-context");
  if (place) context.append(make("strong","",place));
  if (date) context.append(document.createTextNode(" "),make("span","",date));
  const title = make("h2","",heading);
  title.id = "detail-title";
  title.tabIndex = -1;
  header.append(context,title);
  return header;
}
function detailFacts(entries, style = "record-facts") {
  const facts = make("dl",style);
  for (const [label,value] of entries) {
    if (value === null || value === undefined || value === "") continue;
    const pair = make("div");
    pair.append(make("dt","",label),make("dd","",String(value)));
    facts.append(pair);
  }
  return facts;
}
function sourceDetails(label, entries) {
  const section = make("details","record-source");
  section.append(make("summary","",label),detailFacts(entries));
  return section;
}
function openEarthquake(event, trigger, updateUrl = true) {
  if (!event) return;
  const reports = state.feed.items.flatMap(reportsAndCoverage).filter(report => citedEarthquake(report) === event.id);
  const status = quakeStatus();
  const signature = JSON.stringify([event,status,quakes.data?.checked_at,reports.map(report => [report.id,report.title,report.source_name])]);
  if (!updateUrl && state.selectedKind === "earthquake" && $("#detail-dialog").open && signature === quakes.detailSignature) return;
  quakes.detailSignature = signature;
  $("#detail-kind").textContent = "USGS earthquake";
  const content = $("#detail-content");
  delete content.dataset.missing;
  const header = detailHeader("Epicenter",fullDate(event.occurred_at),event.place || event.title || "Earthquake");
  const measures = detailFacts([["Magnitude",event.magnitude],["Depth",event.depth_km + " km"]],"record-measures");
  const source = sourceDetails("USGS record and map coordinates",[
    ["Event ID",event.id],["Epicenter coordinates",event.latitude + "°, " + event.longitude + "°"],
    ["USGS revision",fullDate(event.updated_at)],["Catalogue checked",fullDate(quakes.data?.checked_at)],
    ["Catalogue coverage","Magnitude 4.5 and above in the past seven days"]
  ]);
  content.replaceChildren(header,measures,make("p","record-status",status),source);
  if (state.globe) content.append(globeAction());
  if (reports.length) content.append(relatedReports("Reports citing this USGS event",reports));
  pointPicker("earthquake",event,state.globe?.selectEarthquake(event.id,{center:true}));
  showDetail("earthquake",event,trigger,updateUrl);
}
function openConflict(event, trigger, updateUrl = true) {
  if (!event) return;
  const signature = JSON.stringify([event,conflicts.data?.release_version,conflictStatus()]);
  if (!updateUrl && state.selectedKind === "conflict" && $("#detail-dialog").open && signature === conflicts.detailSignature) return;
  conflicts.detailSignature = signature;
  $("#detail-kind").textContent = "UCDP Candidate event";
  const content = $("#detail-content");
  delete content.dataset.missing;
  const place = [event.country,event.admin1].filter(Boolean).join(" · ");
  const date = conflictDate(event);
  const deaths = event.fatalities_best == null ? "Not reported" : event.fatalities_best.toLocaleString("en");
  const range = event.fatalities_low == null || event.fatalities_high == null
    ? "Not reported" : event.fatalities_low.toLocaleString("en") + "–" + event.fatalities_high.toLocaleString("en");
  const datePrecision = {1:"Exact date",2:"Approx. 2–6 day range",3:"Week-level range",4:"Approx. 8–30 days or month only",5:">1 month to one year"};
  const locationPrecision = {1:"Exact location",2:"Within approx. 25 km of coded point",3:"Second-level administrative area",4:"First-level administrative area",
    5:"Broader area or linear feature",6:"Country-level location",7:"International waters or airspace"};
  const header = detailHeader(place || "Location unspecified",date,event.conflict_name || event.type_label || "Conflict event");
  const measures = make("section","record-impact");
  measures.append(make("h3","","UCDP fatality estimates"),
    detailFacts([["Best estimate",deaths],["Estimated range",range]],"record-measures"));
  const facts = detailFacts([
    ["Type of conflict",event.type_label],["Parties",[event.side_a,event.side_b].filter(Boolean).join(" · ")],
    ["Location",event.where_description],["Location precision",locationPrecision[event.location_precision] || "Not reported"],
    ["Date precision",datePrecision[event.date_precision] || "Not reported"]
  ]);
  const snapshot = conflicts.data;
  const cached = conflicts.failed || snapshot?.status === "stale";
  const status = [cached ? "Cached preliminary record" : "Preliminary record",event.code_status && "UCDP coding status · " + event.code_status].filter(Boolean).join(" · ");
  const source = sourceDetails("Sources and methodology",[
    ["Dataset","Uppsala Conflict Data Program (UCDP) Candidate Events"],["Release",snapshot?.release_version],
    ["Publication cycle",snapshot?.cadence],["Last checked",fullDate(snapshot?.checked_at)],
    ["Data last changed",fullDate(snapshot?.updated_at)],["UCDP event ID",event.id],
    ["Coded coordinates",event.latitude + "°, " + event.longitude + "°"],["Coded sources",event.source_count],
    ["Source attribution",event.source_original],["Data license",snapshot?.license || "CC BY 4.0"]
  ]);
  source.append(make("p","","Candidate records may be revised. UCDP provides the fatality estimates and the precision of the date and location."),
    make("p","","Hegre, Croicu, Eck and Högbladh (2020), “Introducing the UCDP Candidate Events Dataset”."));
  const references = Array.isArray(event.source_references)
    ? event.source_references.filter(value => typeof value === "string" && value.trim())
    : String(event.source_references || "").split(/\s*(?:\/{3,}|"\s*;\s*")\s*/).map(value => value.trim().replace(/^"|"$/g, "")).filter(Boolean);
  if (references.length) {
    source.append(make("h3","","References recorded by UCDP"));
    const list = make("ul");
    for (const reference of references) list.append(make("li","",reference));
    source.append(list);
  }
  content.replaceChildren(header,make("p","record-status",status),measures,facts,source);
  if (state.globe) content.append(globeAction());
  pointPicker("conflict",event,state.globe?.selectConflict(event.id,{center:true}));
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
  const edition = $("#edition-date");
  edition.dateTime = checked || "";
  edition.textContent = checked ? "Edition of " + utc(checked,{day:"numeric",month:"long",year:"numeric"}) : "";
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
  $("#detail-kind").textContent = item.archive ? "Archive · UN General Debate" : statement(item) ? "Official statement" : "News report";
  const group = groupFor(item.id) || item;
  const content = $("#detail-content");
  delete content.dataset.missing;
  const coverage = item.location_label || item.region;
  const publication = item.time_basis === "statement_date" ? "Statement date" : item.time_basis === "source_updated" ? "Updated by publisher" : "Published";
  const header = detailHeader(coverage ? "Publisher coverage · " + coverage : "Publisher coverage unspecified",
    publication + " " + (fullDate(item.published_at) || "time unavailable"),headline(item));
  const sources = state.feed.sources.filter(source => source.id === item.source_id || item.edition_ids?.includes(source.id));
  const cached = item.cached || state.failed || sources.some(source => source.status === "stale" || source.status === "unavailable");
  const curated = sources.some(source => source.status === "curated");
  const topic = item.topics?.length ? item.topics.join(" · ") : item.topic;
  let status = "Check time unavailable";
  if (cached) status = "Cached reporting";
  else if (curated) status = "Editorial selection";
  else {
    const checked = sources.map(source => source.checked_at).filter(Boolean).sort().at(-1);
    if (checked) status = "Checked " + fullDate(checked);
  }
  content.replaceChildren(header,make("p","record-status",[item.source_name,topic,status].filter(Boolean).join(" · ")));
  if (statement(item)) content.append(make("p","translation-note",item.archive
    ? "Archived delegation record. The map shows the country represented."
    : "This headline reflects the issuing authority’s position. The map shows the issuing country."));
  const originalFirst = useOriginal(item);
  const heading = header.querySelector("h2");
  heading.lang = headlineLanguage(item);
  heading.dir = "auto";
  const copy = originalFirst ? item.original_summary : item.summary;
  if (copy) {
    const summary = make("p","detail-summary",copy);
    summary.lang = heading.lang;
    summary.dir = "auto";
    content.append(summary);
  }
  const language = item.original_language || item.language;
  if (item.translated && !originalFirst) {
    const scope = item.original_summary ? "Headline and summary" : "Headline";
    content.append(make("p","translation-note",scope + " machine-translated from " + languageName(language) + ". Verify names and meaning against the original."));
  }
  if (item.original_title || item.original_summary) {
    const original = make("details","original");
    original.append(make("summary","",originalFirst ? "Read automatic English translation" : `Read original ${languageName(language)} text`));
    const text = make("div");
    text.lang = originalFirst ? "en" : language || "und";
    text.dir = "auto";
    if (originalFirst) text.append(make("p","translation-note","Machine translation may change names or meaning. Check the original above."));
    const alternateTitle = originalFirst ? item.title : item.original_title;
    const alternateSummary = originalFirst ? item.summary : item.original_summary;
    if (alternateTitle) text.append(make("h3","",alternateTitle));
    if (alternateSummary) text.append(make("p","",alternateSummary));
    original.append(text);
    content.append(original);
  }
  for (const media of (Array.isArray(item.media) ? item.media : []).slice(0,4)) {
    const figure = mediaFigure(media); if (figure) content.append(figure);
  }
  const source = sourceDetails("Publication details",[
    ["Issuing country",item.issuer],["Issuing office",item.issuer_host],["Last collected",fullDate(item.collected_at)],
    ["Source role",item.role],["Credit",item.author],["Terms",item.license],
    ["Publisher",item.source_name],["Source language",language && languageName(language)],
    ["First collected",fullDate(item.first_seen_at)],["Translation model",item.translated && item.translation_model || ""]
  ]);
  const statuses = {ok:"Available",stale:"Cached after a failed check",unavailable:"Unavailable",curated:"Selected by the editorial desk"};
  for (const entry of sources) {
    const prefix = sources.length > 1 ? entry.name + " · " : "";
    source.append(detailFacts([[prefix + "Source status",statuses[entry.status]],
      [prefix + "Check schedule",entry.cadence],
      [prefix + "Last check",fullDate(entry.checked_at)],
      [prefix + "Last successful check",fullDate(entry.updated_at)]]));
  }
  content.append(source);
  const actions = make("div","dialog-actions");
  const eventId = citedEarthquake(item);
  if (eventId) actions.append(detailLink("earthquake",eventId,"View earthquake in catalogue"));
  const share = button("Copy report link","secondary",() => shareReport(item,content));
  share.prepend(icon("share")); actions.append(share);
  content.append(actions);
  if (item.country_code) actions.append(detailLink("country",item.country_code,"Country profile"));
  if (coverageFor(group).length) {
    const reports = reportsAndCoverage(group).sort((a,b) => Date.parse(a.published_at) - Date.parse(b.published_at));
    const timeline = relatedReports("Coverage timeline",reports);
    timeline.querySelector("h3").after(make("p","translation-note",group.group_method === "headline_similarity"
      ? "Matching original headlines within 24 hours. These reports may share a source."
      : "These reports refer to the same primary publication."));
    reports.forEach((report,index) => {
      const row = timeline.querySelectorAll("li")[index];
      row.querySelector("small").textContent = [fullDate(report.published_at),report.source_name].join(" · ");
      if (report.id === item.id) row.querySelector("a").setAttribute("aria-current","true");
    });
    content.append(timeline);
  }
  pointPicker("report",item,state.globe?.select(item.id,{center:true}));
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
  showDetail(kind,{id},null,false);
}
function handleHash() {
  const match = /^#(report|earthquake|conflict)=(.+)$/.exec(location.hash);
  if (!match) {
    if ($("#detail-dialog").open) $("#detail-dialog").close();
    workspace.navigate();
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
    const event = conflicts.data?.items.find(event => String(event.id) === id);
    if (event && !conflicts.visible.some(visible => String(visible.id) === id)) {
      $("#conflict-search").value = "";
      conflictPage = 0;
      filterConflicts();
    }
    if (event) openConflict(event,null,false);
    else if (!conflicts.pending) missingDetail("conflict",id,conflicts.failed || !conflicts.data?.release_version
      ? conflictStatus() : "This event is outside the current UCDP release snapshot.");
    return;
  }
  if (!state.loaded) return;
  const item = reportFor(id);
  if (item) openStory(item,null,false);
  else {
    const hash = location.hash;
    missingDetail("report",id,"This report is outside the current feed. Checking headline history…");
    workspace.archivedReport(id).then(entry => {
      if (location.hash !== hash || !$("#detail-content").dataset.missing) return;
      if (!entry) {
        missingDetail("report",id,"This report is outside both the current feed and the available headline history.");
        return;
      }
      $("#detail-kind").textContent = "Headline history";
      $("#detail-title").textContent = "Archived publication";
      $("#detail-content .detail-summary").textContent = "This record comes from a previous edition.";
      $("#detail-content").append(entry);
    }).catch(() => {
      if (location.hash === hash && $("#detail-content").dataset.missing) {
        missingDetail("report",id,"This report is outside the current feed. Headline history is temporarily unavailable.");
      }
    });
  }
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
      state.feed = {...feed,items:feed.items.filter(item => item && item.kind !== "telegram" && item.id && item.title).sort((a,b) => Date.parse(groupDate(b)) - Date.parse(groupDate(a)))};
      state.lastRendered = signature;
      setOptions($("#region-filter"),"All regions",values("region").map(v => [v,topicName(v)]));
      setOptions($("#topic-filter"),"All topics",values("topic").map(v => [v,topicName(v)]));
      const reports = state.feed.items.flatMap(reportsAndCoverage);
      setOptions($("#sector-filter"),"All sectors",values("sectors").map(v => [v,topicName(v)]));
      const sources = new Map(reports.map(item => [item.source_id,item.source_name]));
      setOptions($("#source-filter"),"All sources",values("source_id").map(id => [id,sources.get(id) || id]));
      setCountryOptions();
      const languages = [...new Set(reports.map(item => item.original_language || item.language || "en"))]
        .sort((a,b) => languageName(a).localeCompare(languageName(b),"en"));
      setOptions($("#language-filter"),"All languages",languages.map(code => [code,languageName(code)]));
      renderWire();
      workspace.refresh();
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
    workspace.refresh();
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
for (const name of ["region","topic","sector","source","country","language","date"]) {
  $("#" + name + "-filter").addEventListener("change",() => {
    if (name === "region") setCountryOptions();
    if (name === "country") setView("overview");
    changedFilters();
    if (name === "country" && $("#country-filter").value && state.showReportPoints) {
      const lead = filterRows().find(item => item.country_code === $("#country-filter").value);
      if (lead) state.globe?.select(lead.id,{center:true});
    }
  });
}
for (const tab of document.querySelectorAll(".wire-views button")) {
  tab.addEventListener("click",() => {setView(tab.dataset.view);changedFilters();});
}
const advancedFilters = $("#advanced-filters");
$("#headline-language").addEventListener("change",event => {
  try { localStorage.setItem(headlineKey,event.target.value); } catch { /* Use this tab's preference. */ }
  renderWire();
  workspace.refresh();
});
advancedFilters.addEventListener("keydown",event => {
  if (event.key === "Escape" && advancedFilters.open) {
    advancedFilters.open = false;
    advancedFilters.querySelector("summary").focus();
  }
});
document.addEventListener("click",event => {
  if (advancedFilters.open && !advancedFilters.contains(event.target) && !$("#watch-dialog").contains(event.target)) advancedFilters.open = false;
});
$("#search").addEventListener("input",changedFilters);
$("#clear-filter").addEventListener("click",clearFilters);
$("#watch-open").addEventListener("click",() => showWatch());
$("#save-watch").addEventListener("click",saveWatch);
$("#watch-filter").addEventListener("click",() => {
  if (!watchSize()) { showWatch(true); return; }
  state.following = !state.following; changedFilters();
});
$("#more").addEventListener("click",() => { state.limit += 18; renderWire(); });
$("#pause").addEventListener("click",togglePause);
$("#report-toggle").addEventListener("click",() => {
  state.showReportPoints = !state.showReportPoints;
  $("#report-toggle").setAttribute("aria-pressed",String(state.showReportPoints));
  $("#report-legend").hidden = !state.showReportPoints;
  renderWire();
});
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
}
const systemTheme = window.matchMedia("(prefers-color-scheme: light)");
let userTheme;
try {
  const saved = localStorage.getItem(themeKey);
  if (saved === "light" || saved === "dark") userTheme = saved;
} catch { /* Storage may be disabled. */ }
applyTheme(userTheme || (systemTheme.matches ? "light" : "dark"));
systemTheme.addEventListener("change",() => {
  if (!userTheme) applyTheme(systemTheme.matches ? "light" : "dark");
});
$("#theme-toggle").addEventListener("click",() => {
  userTheme = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
  applyTheme(userTheme);
  try { localStorage.setItem(themeKey,userTheme); } catch { /* Apply the preference for this visit. */ }
});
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
  // A new record may already be open when the previous close event is delivered.
  if ($("#detail-dialog").open) return;
  $("#detail-content").replaceChildren();
  if (/^#(report|earthquake|conflict)=/.test(location.hash)) history.replaceState(null,"",location.pathname + location.search + (state.returnHash || ""));
  state.returnHash = null;
  if (state.restoreFocus?.isConnected) state.restoreFocus.focus({preventScroll:true});
});
function refreshData() {
  loadFeed();
  if (quakes.enabled) loadEarthquakes();
  if (conflicts.enabled && (conflicts.failed || Date.now() - conflicts.lastLoad >= 15 * 60000)) loadConflicts();
}
function focusCountry(code) {
  location.hash = "#coverage-globe";
  workspace.navigate();
  clearFilters(false);
  if (!state.showReportPoints) $("#report-toggle").click();
  $("#country-filter").value = code;
  $("#country-filter").dispatchEvent(new Event("change"));
  $("#coverage-globe").focus({preventScroll:true});
  $("#coverage-globe").scrollIntoView({block:"start"});
}
const workspace = createWorkspace({
  state, previousVisit, watchSize, followsReport, showWatch, countryName, headline, headlineLanguage,
  useOriginal, openStory, reportFor, toggleCountry, focusCountry, togglePresentation, reload:() => loadFeed()
});
$("#back-top").addEventListener("click",() => window.scrollTo(0,0));
window.addEventListener("hashchange",handleHash);
workspace.navigate();
document.addEventListener("visibilitychange",() => { if (!document.hidden && !state.paused) refreshData(); });
refreshWatchButton(); renderConflicts(); refreshStatus();
if (location.hash.startsWith("#earthquake=")) handleHash();
if (location.hash.startsWith("#conflict=")) handleHash();
refreshData();
setInterval(() => { refreshStatus(); if (!state.paused && !document.hidden) refreshData(); },60000);
import("./globe.js").then(({createGlobe}) => {
  state.globe = createGlobe($("#globe"),{
    onSelect:id => openStory(reportFor(id),$("#globe canvas[tabindex]")),
    onEarthquakeSelect:id => openEarthquake(quakes.visible.find(event => event.id === id),$("#globe canvas[tabindex]")),
    onConflictSelect:id => openConflict(conflicts.visible.find(event => String(event.id) === String(id)),$("#globe canvas[tabindex]"))
  });
  renderWire();
  state.globe.setEarthquakes(quakes.visible);
  state.globe.setConflicts(conflicts.visible);
  if (!state.selectedId) return;
  let selected, items;
  if (state.selectedKind === "earthquake") {
    selected = quakes.visible.find(event => String(event.id) === state.selectedId);
    if (selected) items = state.globe.selectEarthquake(selected.id,{center:true});
  } else if (state.selectedKind === "conflict") {
    selected = conflicts.visible.find(event => String(event.id) === state.selectedId);
    if (selected) items = state.globe.selectConflict(selected.id,{center:true});
  } else {
    selected = reportFor(state.selectedId);
    if (selected) items = state.globe.select(selected.id,{center:true});
  }
  if (selected && $("#detail-dialog").open && !$("#detail-content").dataset.missing) {
    pointPicker(state.selectedKind,selected,items);
  }
}).catch(() => {
  const message = make("p","globe-error","Globe unavailable. Explore the same coverage in Latest reports.");
  $("#globe").append(message);
  for (const ctl of ["#zoom-in","#zoom-out","#globe-reset"]) $(ctl).disabled = true;
});
