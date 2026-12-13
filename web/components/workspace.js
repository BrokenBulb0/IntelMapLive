import {$, make, button, fullDate} from "./dom.js";
import {countryIndex,unread} from "./reporting.js";
import {directory,profile} from "./countries.js";
import {briefingPage} from "./briefing.js";
import {historyPage,historicalEntry} from "./history.js";
import {heading,link,note,select} from "./views.js";

const alertKey = "intelmap.alertsSeen.v1";
const routes = /^#(?:countries|country=[A-Z]{2}|briefing|history(?:=[A-Z]{2})?)$/;
const emptyHistory = country => ({country,term:"",kind:"",day:"",limit:25});

async function resource(name) {
  const response = await fetch("./data/" + name + ".json",{cache:"no-cache",signal:AbortSignal.timeout(15000)});
  if (!response.ok) throw Error("Missing edition");
  const data = await response.json();
  if (name === "history" && (data.version !== 1 || !Array.isArray(data.items) || !data.checked_at)) throw Error("Invalid history");
  return data;
}

export function createWorkspace(ctx) {
  const root = $("#workspace");
  const desk = document.querySelectorAll("#desk > .desk-heading,#desk > .filter-bar,#desk > .desk-grid");
  const countryFilters = {term:"",region:"",type:""};
  const prefs = {days:7,world:false};
  let archiveFilters = emptyHistory("");
  let active = "", countries, past, generation = 0, alerts = [], seen = 0;
  try { seen = Number(localStorage.getItem(alertKey)) || ctx.previousVisit; } catch { /* Per tab only. */ }
  ctx.setArchiveCountry = code => {
    active = code ? "#history=" + code : "#history";
    history.replaceState(null,"",active);
  };
  let pendingHistory;
  async function loadHistory() {
    if (past && Date.parse(past.checked_at) >= Date.parse(ctx.state.feed.checked_at)) return past;
    if (!pendingHistory) pendingHistory = resource("history").then(data => {
      if (!past || Date.parse(data.checked_at) >= Date.parse(past.checked_at)) past = data;
      return past;
    }).finally(() => { pendingHistory = null; });
    return pendingHistory;
  }
  async function archivedReport(id) {
    if (!/^[a-f0-9]{20}$/.test(id)) return null;
    const data = await loadHistory();
    const item = data.items.find(row => row.id === id);
    if (!item) return null;
    const entry = historicalEntry(ctx,item);
    entry.open = true;
    return entry;
  }
  function markRead() {
    seen = Date.parse(ctx.state.feed.checked_at);
    try { localStorage.setItem(alertKey,String(seen)); } catch { /* Per tab only. */ }
    refresh();
  }
  function refresh() {
    const {feed} = ctx.state;
    ctx.status = new Map(feed.sources.map(s => [s.id,s.status]));
    if (feed.checked_at && !seen) {
      seen = Date.parse(feed.checked_at);
      try { localStorage.setItem(alertKey,String(seen)); } catch { /* Per tab only. */ }
    }
    alerts = ctx.watchSize() ? unread(feed.items,seen,feed.checked_at,ctx.followsReport) : [];
    const indicator = $("#alert-indicator");
    indicator.hidden = !alerts.length;
    indicator.parentElement.setAttribute("aria-label",alerts.length ? "Briefing · " + alerts.length + " new matches" : "Briefing");
    if (active) draw();
  }
  async function draw(moveFocus = false) {
    const request = ++generation;
    const route = active;
    const {feed,failed,loaded,paused} = ctx.state;
    const isHistory = route.startsWith("#history");
    if (!route) return;
    if (moveFocus) root.replaceChildren(note("Loading…"));
    if (!loaded && !isHistory) {
      if (failed) root.replaceChildren(note("Could not load this edition."),button("Retry","page-button",ctx.reload));
      return;
    }
    let historyFailed = false;
    try {
      if (isHistory) {
        try { await loadHistory(); }
        catch (error) {
          if (!past) throw error;
          historyFailed = true;
        }
      } else if (!isHistory && route !== "#briefing" && !countries) {
        countries = await resource("countries");
      }
    } catch {
      if (request === generation) root.replaceChildren(note("This section could not be loaded."),
        button("Try again","page-button",() => draw(true)));
      return;
    }
    if (generation !== request) return;
    // Restore keyboard focus, filter text and expanded records across background checks.
    const oldControl = root.contains(document.activeElement) && document.activeElement;
    const focusLabel = oldControl?.getAttribute?.("aria-label");
    const cursor = oldControl?.selectionStart;
    const opened = new Set([...root.querySelectorAll("details[open]")].map(node => node.dataset.id));
    root.replaceChildren();
    if (route === "#briefing") briefingPage(root,ctx,prefs,alerts,markRead,draw);
    else if (isHistory) {
      historyPage(root,ctx,past,archiveFilters);
      for (const row of root.querySelectorAll("details")) row.open = opened.has(row.dataset.id);
    } else {
      const index = countryIndex(countries,feed.items);
      if (route === "#countries") directory(root,ctx,index,countryFilters);
      else {
        const country = index.get(route.slice(-2));
        if (country) profile(root,ctx,country);
        else heading(root,"Country unavailable","Choose a country in the directory.",link("← All countries","#countries"));
      }
    }
    const header = root.querySelector(".page-head");
    const status = [];
    if (historyFailed) status.push("History refresh failed. Showing the last loaded edition.");
    if (failed) status.push("Feed refresh failed.");
    if (paused) status.push("Automatic updates paused.");
    if (!isHistory && route !== "#briefing") status.push("Edition checked " + fullDate(feed.checked_at));
    const options = make("div","page-options");
    options.append(note(status.join(" ")),select("Headline language",[["","Original headlines"],["en","English when available (automatic)"]],
      $("#headline-language").value,language => {
        $("#headline-language").value = language;
        $("#headline-language").dispatchEvent(new Event("change"));
      }));
    header.after(options);
    if (moveFocus) $("#page-title").focus({preventScroll:true});
    else if (focusLabel) {
      const control = [...root.querySelectorAll("[aria-label]")].find(node => node.getAttribute("aria-label") === focusLabel);
      control?.focus({preventScroll:true});
      if (control?.type === "search") control.setSelectionRange(cursor,cursor);
    }
  }
  function navigate() {
    const hash = location.hash;
    const route = routes.test(hash) ? hash : "";
    const previous = active;
    const target = hash === "#coverage-globe" || hash === "#layers" ? "#coverage-globe"
      : route.startsWith("#country=") ? "#countries" : route.split("=")[0] || "#wire";
    for (const a of document.querySelectorAll(".mast-inner nav a")) {
      if (a.hash === target) a.setAttribute("aria-current","page");
      else a.removeAttribute("aria-current");
    }
    if (route === active) return;
    active = route;
    generation++;
    root.hidden = !route;
    for (const el of desk) el.hidden = !!route;
    if (route) {
      if (ctx.state.presentation) ctx.togglePresentation();
      if (route.startsWith("#history")) archiveFilters = emptyHistory(route.split("=")[1] || "");
      window.scrollTo({top:0,behavior:"instant"});
      draw(true);
    } else if (previous) {
      root.replaceChildren();
      const el = ["#coverage-globe","#layers","#wire"].includes(hash) ? $(hash) : $("#desk");
      el.scrollIntoView({behavior:"instant",block:"start"});
    }
  }
  return {navigate,refresh,archivedReport};
}
