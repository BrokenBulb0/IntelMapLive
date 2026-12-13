import {make,button,fullDate} from "./dom.js";
import {briefing,statement} from "./reporting.js";
import {heading,byline,note,panel,select,entry,entries} from "./views.js";

function download(ctx,selection,days,personal) {
  const lines = [personal ? "IntelMap Live · Watchlist briefing" : "IntelMap Live · World briefing",
    days + (days === 1 ? " UTC calendar day" : " UTC calendar days") + " through " + fullDate(ctx.state.feed.checked_at),
    "Selected headlines by publisher area. Check machine translations against the original."];
  for (const [title,items] of [["Reports",selection.news],["Official statements",selection.statements]]) {
    if (!items.length) continue;
    lines.push("",title,"");
    for (const item of items) {
      const place = item.country_code ? ctx.countryName(item.country_code) : item.region;
      lines.push(place + " · " + ctx.headline(item),byline(ctx,item));
      if (item.translated && !ctx.useOriginal(item)) lines.push("Original · " + item.original_title);
      if (item.author || item.license) lines.push([item.author,item.license].filter(Boolean).join(" · "));
      lines.push("");
    }
  }
  const a = make("a");
  const url = URL.createObjectURL(new Blob([lines.join("\n")],{type:"text/plain;charset=utf-8"}));
  a.href = url;
  a.download = "intelmap-" + ctx.state.feed.checked_at.slice(0,10) + ".txt";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url),1000);
}

export function briefingPage(root,ctx,prefs,alerts,markRead,redraw) {
  const {feed} = ctx.state;
  const following = ctx.watchSize() > 0;
  const personal = following && !prefs.world;
  const selection = briefing(feed.items,feed.checked_at,prefs.days,personal ? ctx.followsReport : () => true);
  const actions = heading(root, personal ? "Your briefing" : "World briefing",
    "The latest headline per country or regional source, through " + fullDate(feed.checked_at) + ".");
  if (following) actions.append(select("Briefing scope",[["watch","Watchlist"],["world","Worldwide"]],
    personal ? "watch" : "world",v => {prefs.world = v === "world";redraw();}));
  actions.append(select("Edition period",[["1","Edition day"],["7","7 days"]],String(prefs.days),
    value => {prefs.days = Number(value);redraw();}));
  const save = button("Download .txt","page-button",() => download(ctx,selection,prefs.days,personal));
  save.disabled = !selection.available;
  actions.append(save);
  const grid = make("div","page-grid");
  const reports = panel("Top reports");
  entries(ctx,reports,selection.news,"No reports in this selection. Try a wider period or change the watchlist.");
  const aside = make("div","page-stack");
  const inbox = panel("Watchlist alerts");
  const edit = button(following ? "Edit watchlist" : "Create watchlist","text-action",() => ctx.showWatch());
  if (!following) {
    inbox.append(note("Follow countries, topics, regions or sectors to see new matches on this device."));
  } else if (!alerts.length) {
    inbox.append(note("You’re up to date. New matches from the feed will appear here."));
  } else {
    inbox.append(note(alerts.length + (alerts.length === 1 ? " new match" : " new matches") + " in the current feed."));
    const list = make("div","alert-list");
    for (const item of alerts) list.append(entry(ctx,item,statement(item) ? "Official statement" : "Report"));
    inbox.append(list,button("Mark all as read","page-button",markRead));
  }
  inbox.append(edit);
  const official = panel("Official statements");
  entries(ctx,official,selection.statements,"No statements in this selection.");
  aside.append(inbox,official);
  grid.append(reports,aside);
  root.append(grid,note("Up to five reports and three statements from the current feed, ordered by publication date. Days use UTC. Archived UN addresses are excluded."));
}
