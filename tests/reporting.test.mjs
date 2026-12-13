import test from "node:test";
import assert from "node:assert/strict";
import {
  briefing, countryIndex, coverageFor, groupDate, matchedGroups, reportsAndCoverage,
  searchHistory, unread,
} from "../web/components/reporting.js";

const checked = "2026-12-07T00:20:00Z";
const midnight = "2026-12-07T00:00:00Z";
const all = () => true;
const ids = rows => rows.map(row => row.id);
function report(id, fields = {}) {
  return {
    id, title: id, kind: "publisher", url: "https://example.org/" + id,
    country_code: "EC", source_id: "local", published_at: midnight, first_seen_at: midnight,
    ...fields,
  };
}
function statement(id, fields = {}) {
  return report(id, {kind: "official", report_type: "statement", published_at: "2026-12-07", ...fields});
}

test("country profiles distinguish absent, archived, official and local coverage", () => {
  const countries = {AR: {name: "Argentina"}, PE: {name: "Peru"}, EC: {name: "Ecuador"}, CL: {name: "Chile"}};
  const archive = statement("archive", {archive: true, country_code: "PE", published_at: "2026-09-21"});
  const issuer = statement("issuer", {country_code: "CL"});
  const local = report("local", {coverage: [report("latest", {published_at: checked})]});
  const index = countryIndex(countries, [archive, issuer, local, statement("minister"), report("unknown", {country_code: null})]);
  assert.equal(index.size, 4);
  assert.equal(index.get("AR").type, "empty");
  assert.equal(index.get("AR").latest, undefined);
  assert.equal(index.get("PE").type, "archive");
  assert.deepEqual(index.get("PE").archive, [archive]);
  assert.deepEqual(index.get("PE").statements, []);
  assert.equal(index.get("CL").type, "statement");
  assert.deepEqual(index.get("CL").statements, [issuer]);
  assert.equal(index.get("EC").type, "direct");
  assert.deepEqual(ids(index.get("EC").news), ["latest", "local"]);
  assert.deepEqual(ids(index.get("EC").statements), ["minister"]);
  assert.equal(index.get("EC").latest, checked);
});

test("history combines country, date and type with multilingual and revised headline search", () => {
  const row = report("news", {
    title: "Exports rose", original_title: "Creció la exportación",
    source_name: "Periódico de Quito", revisions: [{title: "Cifras preliminares"}],
  });
  const speech = statement("speech", {title: "Exports rose"});
  const rows = [row, speech, report("abroad", {country_code: "PE", title: row.title})];
  assert.deepEqual(searchHistory(rows, {}), rows);
  for (const term of ["  CRECIO ", "exportacio\u0301n", "periodico", "preliminares", "exports"]) {
    assert.deepEqual(searchHistory(rows, {term, country: "EC", day: "2026-12-07", kind: "report"}), [row]);
  }
  assert.deepEqual(searchHistory(rows, {term: "", kind: "statement", day: "2026-12-07"}), [speech]);
  assert.deepEqual(searchHistory(rows, {term: "exports", day: "2026-12-06"}), []);
});

test("coverage excludes duplicate URLs, invalid entries and Telegram", () => {
  const child = report("child");
  const lead = report("lead", {coverage: [
    null, {}, report("lead"), child, {...child, id: "same-url"}, report("channel", {kind: "telegram"}),
  ]});
  assert.deepEqual(coverageFor(lead), [child]);
  assert.deepEqual(reportsAndCoverage(lead), [lead, child]);
  assert.deepEqual(coverageFor(report("alone")), []);
});

test("filtering by publisher promotes a matching member and reorders groups without mutating the feed", () => {
  const group = report("lead", {
    published_at: checked, source_id: "elsewhere", group_method: "headline", coverage_updated_at: checked,
    coverage: [report("second"), report("third", {published_at: "2026-12-06T22:00:00Z"})],
  });
  const groups = [group, report("solo", {published_at: "2026-12-07T00:10:00Z"})];
  const original = structuredClone(groups);
  assert.equal(matchedGroups(groups, all)[0], group);
  const filtered = matchedGroups(groups, item => item.source_id === "local");
  assert.deepEqual(ids(filtered), ["solo", "second"]);
  assert.deepEqual(ids(reportsAndCoverage(filtered[1])), ["second", "third"]);
  assert.equal(groupDate(filtered[1]), midnight);
  assert.equal(filtered[1].group_method, "headline");
  assert.deepEqual(matchedGroups(groups, () => false), []);
  assert.deepEqual(groups, original);
});

test("publisher profiles and watchlist briefings use each member's own country", () => {
  const child = report("local", {country_code: "PE", source_id: "peru"});
  const lead = report("lead", {coverage: [child]});
  const profiles = countryIndex({EC: {name: "Ecuador"}, PE: {name: "Peru"}}, [lead]);
  assert.deepEqual(ids(profiles.get("EC").news), ["lead"]);
  assert.deepEqual(ids(profiles.get("PE").news), ["local"]);
  const personal = briefing([lead], checked, 1, item => item.country_code === "PE");
  assert.equal(personal.available, 1);
  assert.deepEqual(ids(personal.news), ["local"]);
  assert.deepEqual(coverageFor(personal.news[0]), []);
});

test("alerts use collection time in (last read, checked] and select only followed group members", () => {
  const lead = report("unfollowed", {
    country_code: "PE",
    coverage: [report("new", {published_at: "2026-11-30T11:00:00Z", first_seen_at: checked})],
  });
  const rows = [
    report("already-read"), lead, report("future", {first_seen_at: "2026-12-07T00:20:01Z"}),
    statement("archived", {archive: true, first_seen_at: checked}),
    statement("new-statement", {first_seen_at: "2026-12-07T00:15:00Z"}),
  ];
  const follows = row => row.country_code === "EC";
  assert.deepEqual(ids(unread(rows, Date.parse(midnight), checked, follows)), ["new", "new-statement"]);
  assert.deepEqual(unread(rows, Date.parse(checked), checked, follows), []);
});

test("one alert per group, ordered by its newest matching observation", () => {
  const grouped = report("lead", {coverage: [report("child", {first_seen_at: checked})]});
  const solo = report("solo", {first_seen_at: "2026-12-07T00:10:00Z"});
  const alerts = unread([solo, grouped], Date.parse(midnight) - 1, checked, all);
  assert.deepEqual(ids(alerts), ["lead", "solo"]);
  assert.deepEqual(ids(coverageFor(alerts[0])), ["child"]);
});

test("briefings respect UTC day boundaries, day-only statements and the edition cutoff", () => {
  const rows = [
    report("today"), statement("statement"), statement("archive", {archive: true}),
    report("future", {published_at: "2026-12-07T00:20:01Z", country_code: "FR"}),
    report("yesterday", {published_at: "2026-12-06T23:59:59Z", country_code: "JP"}),
    statement("first-day", {published_at: "2026-12-01", country_code: "AR"}),
    report("too-old", {published_at: "2026-11-30T23:59:59Z", country_code: "CA"}),
  ];
  const today = briefing(rows, checked, 1, all);
  assert.equal(today.available, 2);
  assert.deepEqual(ids(today.news), ["today"]);
  assert.deepEqual(ids(today.statements), ["statement"]);
  const week = briefing(rows, checked, 7, all);
  assert.equal(week.available, 4);
  assert.deepEqual(ids(week.news), ["today", "yesterday"]);
  assert.deepEqual(ids(week.statements), ["statement", "first-day"]);
  assert.deepEqual(briefing(rows, checked, 7, () => false), {news: [], statements: [], available: 0});
});

test("briefings count matching groups and cap diverse selections at five reports and three statements", () => {
  const regional = (id, source_id) => report(id, {country_code: null, source_id});
  const rows = [
    report("older"), report("newest", {published_at: checked, coverage: [report("related")]}),
    regional("global", "un"), regional("repeat", "un"), regional("regional", "regional"),
    ...["PE", "CL", "AR"].map(country_code => report(country_code, {country_code})),
    ...["EC", "EC", "PE", "CL", "AR"].map((country_code, i) => statement("s" + i, {country_code})),
  ];
  const selected = briefing(rows, checked, 1, all);
  assert.equal(selected.available, rows.length);
  assert.deepEqual(ids(selected.news), ["newest", "global", "regional", "PE", "CL"]);
  assert.deepEqual(ids(selected.statements), ["s0", "s2", "s3"]);
});
