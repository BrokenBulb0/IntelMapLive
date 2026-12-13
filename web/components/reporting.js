// Keep the source record intact when changing how a group is presented.
export const statement = item => item.report_type === "statement";
export const groupDate = item => item.coverage_updated_at || item.published_at;
export function coverageFor(item) {
  if (!Array.isArray(item.coverage)) return [];
  const urls = new Set([item.url]);
  return item.coverage.filter(entry => {
    if (!entry || entry.kind === "telegram" || !entry.url || urls.has(entry.url)) return false;
    urls.add(entry.url);
    return true;
  });
}
export const reportsAndCoverage = item => [item, ...coverageFor(item)];
export const newestFirst = (a,b) => Date.parse(groupDate(b)) - Date.parse(groupDate(a));
export const normalize = value => String(value).normalize("NFKD").replace(/\p{M}/gu,"").toLowerCase().trim();

export function matchedGroups(groups, matches) {
  const result = [];
  for (const group of groups) {
    const members = reportsAndCoverage(group);
    const filtered = members.filter(matches);
    if (!filtered.length) continue;
    if (filtered.length === members.length) {
      result.push(group);
      continue;
    }
    const [first, ...coverage] = filtered;
    const lead = {...first, coverage, group_method:group.group_method};
    lead.coverage_updated_at = filtered.map(row => row.published_at).sort().at(-1);
    result.push(lead);
  }
  return result.sort(newestFirst);
}

export function countryIndex(countries, groups) {
  const index = new Map(Object.entries(countries).map(([code, info]) =>
    [code,{code, name:info.name, region:info.region, news:[], statements:[], archive:[]}]));
  for (const item of groups.flatMap(reportsAndCoverage)) {
    const country = index.get(item.country_code);
    if (country) country[item.archive ? "archive" : statement(item) ? "statements" : "news"].push(item);
  }
  for (const country of index.values()) {
    const {news,statements,archive} = country;
    for (const list of [news,statements,archive]) list.sort((a,b) => Date.parse(b.published_at) - Date.parse(a.published_at));
    country.type = news.length ? "direct" : statements.length ? "statement" : archive.length ? "archive" : "empty";
    country.latest = [news[0],statements[0],archive[0]].filter(Boolean).map(row => row.published_at).sort().at(-1);
  }
  return index;
}

// Use calendar days in UTC so day-only statements never acquire an invented hour.
export function briefing(groups, checked, days, matches) {
  const end = Date.parse(checked);
  const start = Math.floor(end / 86400000) * 86400000 - (days - 1) * 86400000;
  const selected = matchedGroups(groups, item => !item.archive && matches(item)
    && Date.parse(item.published_at) >= start && Date.parse(item.published_at) <= end);
  function diverse(rows, limit) {
    const areas = new Set(), picks = [];
    for (const row of rows) {
      const area = row.country_code || row.source_id;
      if (!areas.has(area)) {
        areas.add(area);
        picks.push(row);
      }
      if (picks.length === limit) break;
    }
    return picks;
  }
  return {news:diverse(selected.filter(row => !statement(row)),5),
          statements:diverse(selected.filter(statement),3), available:selected.length};
}

export function unread(groups, after, checked, matches) {
  const lastSeen = group => Math.max(...reportsAndCoverage(group).map(row => Date.parse(row.first_seen_at)));
  return matchedGroups(groups, row => !row.archive && matches(row)
    && Date.parse(row.first_seen_at) > after && Date.parse(row.first_seen_at) <= Date.parse(checked))
    .sort((a,b) => lastSeen(b) - lastSeen(a));
}

export function searchHistory(rows, {country,kind,term = "",day} = {}) {
  const query = normalize(term);
  return rows.filter(item => (!country || item.country_code === country)
    && (!kind || (kind === "statement" ? statement(item) : !statement(item)))
    && (!day || item.published_at.startsWith(day))
    && (!query || normalize([item.title,item.original_title,item.source_name,item.location_label,
      ...(item.revisions || []).map(row => row.title)].join(" ")).includes(query)));
}
