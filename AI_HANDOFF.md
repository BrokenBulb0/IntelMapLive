# IntelMap Live — handoff for the next AI

Updated 13 December 2026. Read this together with README.md and AGENTS.md.

## Mission and user intent

The user wants a more professional, useful 3D global intelligence workspace inspired by “God’s Eye”. They specifically care that the planet and continents are oriented correctly, the globe has broad global coverage, reports can be filtered precisely, sources are credible, eligible media appears alongside news, and the page offers light and dark themes. They asked for military-conflict and drug-trafficking sources across the world, and asked that work continue until complete.

The public application is currently an English-language newsroom with direct publisher feeds, a 3D globe, monthly UCDP conflict events, and USGS earthquakes. The existing general-news feed has publishers covering all continents and some non-English feeds, with specialist organized-crime data still to be added. Recommended sources below are research for the next implementation, not features already in the app.

The user previously asked for CI/CD testing and a GitHub Pages deploy. The existing Pages workflow deploys after a passing CI run and on its scheduled refresh. The live URL is https://brokenbulb0.github.io/IntelMapLive/.

## Workspace and history, 13 December 2026

The public reader now has hash routes for Countries, country profiles, Briefing and History. `web/components/` holds the views and shared selection logic. `web/workspace.css` styles the new sections. Retain the static GitHub Pages path and the original WebGL renderer. Device-local alerts are based on first collection, with an explicit mark-read action. They do not send messages or require accounts. Briefings select original headlines and keep statements separate. There are no billing, sign-in or cross-device services.

The bundled edition checked at 22:23 UTC has 422 feed records, 437 retained headlines including 140 outside the current feed, 102 USGS records and 2,418 UCDP events. UN News Peace and Security and the Reserve Bank of Australia retained cached data at this check. The new NL, SR, DO, PH and ES feeds returned 36 records. Numbers change on refresh. Source and translation rules live in local_publishers.py and tools/translation/translate-feed.mjs.

- `story_groups.py` runs after manual primary-link grouping. Original language, type, jurisdiction, headline and a bounded window all matter. Never use the grouping as independent verification.
- `public_history.py` maintains `web/data/history.json` with title revisions, attribution and publication and check dates. It restores from the last public edition and updates after translation on Pages. A failed history update retains its last validated file. The reader flags any delay relative to the feed. Empty, looping and oversized automatic translations fall back to the original. The initial editions start on 9 December 2026. Retention is bounded to 30 days, 2,000 rows and 5 MB.
- `history_store.py` is an optional longer-lived SQL archive. `newsroom.py serve` indexes on startup and after refresh. SQLite is private under `.intelmap/`. PostgreSQL requires psycopg and `INTELMAP_DATABASE_URL`. The Python host exposes the read-only API in `history_api.py`. Pages can import to a configured database via a repository secret but serves JSON only. No persistent hosted PostgreSQL instance was provisioned.
- Baseline main at 5918662 was the prior public release. Check current CI and Pages results plus deployed assets before reporting this release as live.

## Reader experience update, 13 December 2026

The public reader shows reports and event details inside the site. Publisher names, dates, checks, UCDP attribution and editorial media credits remain visible as text. The public feed excludes Telegram clippings. The source directory, embeds and outbound reading links have been removed. Raw provenance URLs remain in snapshot metadata.

The public reader defaults to the publisher's original headline because automatic translations can corrupt proper names. English machine translation is available in the reader or via More filters. The preference persists locally. The reading views are Overview, Latest news and Statements. Overview reduces repetition to one item per publisher country or regional feed. Selecting a country shows both local reporting and government statements. Publication geography describes the issuer. The statement index is separate from news reporting and event layers. Spanish-language sources for EC, PE, CO, CL, AR and MX are defined in local_publishers.py. National statement metadata comes from Diplomatic Pulse via national.py. Its public search endpoint is not a guaranteed service. The 22:23 UTC sample has local reports for 21 countries and indexed statements only for 135. Coverage is uneven and some statements are old. The remaining 39 countries rely solely on archived national addresses. There are 41 September records in editorial/national-addresses.json, including two countries that now also have direct sources. These are static reference records and must never enter Latest news. Dominica and Lithuania use the date of the statement. Replace each archive fallback with verified national feeds as they become available. A country in the picker does not mean a domestic newsroom is connected. The 195 reference points in web/data/countries.json are a geographic lookup only.

Pages now restores the previous valid deployed files before each refresh, preserving first-seen dates and previous reports on outages. It refuses to replace UCDP with an older monthly version or a smaller copy of the same release. Source failures return nonzero even when only UCDP fails. The freshness indicator distinguishes a new check from a changed monthly release.

The UCDP importer now accepts signed geographic coordinates. A regression test covers all hemispheres. The conflict catalogue supports search and pagination across the release. Globe points use contrasting outlines. A point picker in the reader lists records sharing coordinates. A corrected 26.0.10 release contains 2,418 events, including 810 omitted previously. Search filters the list and map together.

## Current repository and behavior

- README.md: local use, publishing, current data layers, editorial/media rights, translation, Telegram desk, and test commands.
- AGENTS.md: durable instructions and data-quality requirements for AI contributors.
- newsroom.py: publisher source catalogue, RSS/Atom reader, language/media metadata, translations metadata, static JSON feed, local server and refresh loop.
- conflicts.py: official UCDP monthly Candidate Events CSV loader and 180-day mapped event snapshot.
- earthquakes.py: USGS 7-day GeoJSON feed for magnitude 4.5+ events.
- web/index.html, web/styles.css, web/app.js: page, styles, filters, report feed, details, theme, watchlist, layer controls and accessibility.
- web/globe.js: WebGL globe, local Earth texture, map projection, markers, clusters and rotation/zoom controls.
- web/data/feed.json, web/data/history.json, web/data/conflicts.json, web/data/earthquakes.json: public JSON snapshots; these are generated data and can be older than the live site's current snapshots.
- tests/: offline unit tests for newsroom, UCDP, Telegram desk and aviation dates.
- tools/ci/validate_static_site.py: snapshot validation before Pages publication.
- .github/workflows/ci.yml: Python 3.10 and 3.13, Node 22, PostgreSQL 17 and Docker integration tests.
- .github/workflows/pages.yml: refreshes source snapshots every 30 minutes (at minutes 17 and 47), attempts headline translation, validates JSON and publishes web/. A scheduled run can publish existing snapshots if an upstream source is unavailable; each layer exposes status.
- app.py and telegram_listener.py: legacy local Streamlit/Telethon stack; the public newsroom works independently.

The baseline before this reader release was main at 97b78b4, “Keep the WebGL globe atlas north-up”. Recent history also includes 757167f, “Set a north-up initial globe view”, and 70494b6, “Cluster UCDP events at global scale”.

## Globe orientation: resolved root cause

The reported “upside-down continents” bug was the Earth atlas texture, not the event coordinates. In web/globe.js, the sphere mesh defines texture v=0 at the north pole and the HTML canvas has its northern row at the top. Setting gl.UNPACK_FLIP_Y_WEBGL to 1 inverted the atlas. It is now 0 at web/globe.js around line 232. The initial camera view is centered at longitude -20°, latitude 0° and reset shows the geographic north-up view; a fixed N-up compass is in web/index.html.

A direct WebGL texture-upload check confirmed the top canvas row maps to v=0. A Chromium WebGL run using SwiftShader verified north-up land and marker positioning. Browser checks also covered mobile layouts, country filters, grouped points, keyboard navigation and internal-only reader links. If the user still sees inverted land after this fix, first hard-refresh the deployed page to clear cached JavaScript, then inspect the live asset/build. Do not try another longitude/latitude sign flip without checking the atlas orientation and markers separately.

The first country reader release b0c6422 passed CI and Pages. Its live HTML, JS and CSS matched main. The 5918662 release gave original-language headlines priority. Compare the latest successful workflow SHA and deployed HTML, JS and CSS before claiming a specific production version.

## Data interpretation and current coverage

### Reporting wire

newsroom.py maps reports to the jurisdiction centroid of their publisher. The UI deliberately calls these “publisher coverage areas” or “coverage footprint”. A pin in Brazil for a Brazilian publisher is not a claim that the article's event happened in Brazil. Global publisher stories may have no pin. Do not change this distinction to make the map look busier.

The catalogue has 31 direct feeds and a national statement index, including two UN News editions, with current coverage including North America, Europe, Asia, South America, Africa, Oceania, Latin America, and MENA. Some are in French, Hindi, and Portuguese; the Pages workflow attempts automatic headline translation while retaining source-language metadata. This is geographic representation of publishers, not even or complete coverage of each region.

The browser reads static snapshots. The GitHub workflow refreshes and republishes every 30 minutes; this is a scheduled collection cycle, not continuous telemetry. The local server refreshes every 15 minutes by default. Each source has checked/updated status; if stale, preserve and label the last successful snapshot.

### Conflict events

The current map event layer is the latest official monthly UCDP Candidate Events dataset, with up to 180 days of records. Each record carries event dates, violence type, parties, event/location precision, source references, and UCDP best/low/high fatality estimates. Candidate events are preliminary and may be revised. The monthly cadence is not real-time battlefield monitoring. The snapshot includes release, coverage dates, license and status.

### Earthquakes

USGS GeoJSON reports magnitude 4.5+ earthquakes from the past seven days. Details include origin time, magnitude, depth, update time, and source event page. Keep this existing domain and its controls intact.

Scheduled Pages refreshes should update deployed data, but local JSON can lag. Inspect the displayed timestamps and workflow results before making freshness claims.

## Recommended sources for the next phase

These are candidates to validate and integrate. Their roles differ: some provide coded events, while others provide analysis, seizures or country-level context.

| Source | Analyst value and recommended role | Access and key caveat |
| --- | --- | --- |
| [ACLED API](https://acleddata.com/api-documentation/getting-started) | Add a separately named, more frequently updated geocoded political-violence / armed-conflict event layer. Useful beside UCDP, not merged into it. | API access requires an ACLED account and authentication. Check current access terms, licensing and allowed public redistribution. If the user has access, put credentials in GitHub Secrets; never commit them. See [ACLED access FAQ](https://acleddata.com/faq/how-can-i-access-and-use-acled-data). |
| [UCDP Candidate Events](https://ucdp.uu.se/downloads/) | Keep as the transparent, monthly baseline already implemented. | Preliminary monthly candidate records; precision codes, fatality estimates and revisions must remain visible. |
| [International Crisis Group RSS](https://www.crisisgroup.org/rss-0) | Expert country/region analysis and CrisisWatch as context in the reporting wire, including Africa, Asia-Pacific, Europe, Latin America/Caribbean, MENA and global items. | Analysis/publications are not a geocoded incident feed. Official regional feeds include /rss/1 (Africa), /rss/30 (Asia-Pacific), /rss/56 (Europe), /rss/73 (Latin America and Caribbean), /rss/81 (MENA), and /rss/139 (Global). Validate endpoints and dates before adding. |
| [Africa Center for Strategic Studies research](https://africacenter.org/research/) | Specialist African security analysis and regional context; the site also publishes in English, French, Portuguese and Arabic. | Treat it as an institutional perspective and analysis source, not event verification. Do not assume an RSS endpoint; verify a machine-readable feed or use carefully curated links. See [publication subscriptions](https://africacenter.org/subscribe/). |
| [InSight Crime](https://insightcrime.org/) / [InSight Crime en español](https://insightcrime.org/es/) | Specialist investigations, criminal networks, drug trafficking and country reporting across Latin America and the Caribbean. Add English and Spanish reporting to the wire. | Editorial/investigative reporting, not comprehensive event-coded seizure data. The official [RSS page](https://insightcrime.org/uncategorized/rss-feeds/) links English news and investigation categories; verify current feed URLs, dates, and a Spanish feed before integration. |
| [UNODC Individual Drug Seizures dataset](https://dmp.unodc.org/downloadIDS/) | Candidate global event layer for individually reported drug seizures, if the public spreadsheets contain usable date and coordinate fields. | It covers significant seizures reported by participating national members, not every seizure or total trafficking. Check duplicate records, coordinate precision, license and current update schedule; label points “reported seizures”. The public page described records through June 2026 and a planned next update in H1 2027 at the time researched. |
| [Global Organized Crime Index downloads](https://ocindex.net/downloads/2025/) | Country-level criminality/resilience and drug-market indicators, as a separate choropleth or country profile, not event dots. | Periodic index (2025 edition), not live incident data. Preserve methodology, year, definitions and uncertainty. |
| [UNODC World Drug Report 2026 data portal](https://data.unodc.org/wdr2026) | Country/region context for cultivation, production and supply indicators. | Periodic official statistics, not a live route map or current flow sensor. Show reporting year and source definition. |
| [EUDA publications and RSS](https://www.euda.europa.eu/publications/subscribe_en) | European drug-market, wastewater, early-warning and threat-assessment reporting. | Primarily Europe and analysis/publications. Verify RSS URL and date behavior; do not map a document to an event point. |
| [Europol organized drug crime](https://www.europol.europa.eu/crime-areas/trade-in-illicit-drugs) | Official operational releases and strategic analysis on European criminal networks and trafficking. | Official releases are not a complete event dataset. Its RSS/date fields may need custom parsing; do not silently replace a missing publication date with collection time. |
| [ReliefWeb API](https://apidoc.reliefweb.int/) | Humanitarian and civilian-impact context, with reports searchable by country, source and date. | API use requires an approved appname. Reports are not incident coordinates; show the report's country/source metadata, and request approval before building a dependent integration. |
| [GI-TOC regional observatories](https://globalinitiative.net/) | Specialist organized-crime analysis beyond Latin America, including Africa, the Sahel/MENA, Europe and Asian regions. | Use as expert analysis and regional context. Confirm current regional scope and feeds; do not invent an RSS endpoint or event coordinates. |

For high-recall media monitoring, a separately labeled media-signal layer could be evaluated later, but it must not be presented as verified events. Cross-check claims against primary reporting or coded datasets before assigning an event location.

## Suggested implementation order

1. Confirm which new sources actually expose stable dates, jurisdictions/coordinates, licenses and usable refresh paths. Keep analysis feeds in the wire; only event data belongs on the globe as event pins.
2. Add verified regional analysis sources (for example Crisis Group and InSight Crime English/Spanish) to newsroom.py. Check timestamps, canonical URLs, languages and source jurisdiction; clearly retain the “publisher coverage” marker semantics.
3. Inspect the UNODC seizures workbook schema and terms. If dates, coordinates, unique IDs and definitions are consistent, build a separate snapshot/module with explicit reported-seizure status, precision, source attribution and limitations. Keep data sparse/stale states honest.
4. Add ACLED only after legitimate API access and redistribution terms are resolved. Store credentials in GitHub Actions secrets and make unauthenticated local refresh fail gracefully while retaining the prior snapshot.
5. Consider the Global Organized Crime Index as an annual/periodic country context layer. Keep its scores separate from point events.
6. Expand local/regional publishers and expert institutions across underrepresented parts of Africa, South and Southeast Asia, Central Asia, Pacific/Oceania and the Caribbean. Use local languages where an official feed is available; keep original headlines beside translations.
7. Implement each layer end-to-end: source registry/directory, refresh status, checked/update timestamps, clear legend and filters, accessible details, provenance, offline tests, static snapshot validation, and mobile/theme review. Then verify CI and Pages deployment.

## Working commands

From the repository root:

    python3 newsroom.py serve

Open http://127.0.0.1:8765/. This serves web/ and refreshes feeds every 15 minutes by default.

    python3 newsroom.py refresh

Refresh publisher, earthquake and UCDP public JSON snapshots once. A partial refresh can return status 1 while retaining successful or prior source data.

    python3 -m unittest discover -s tests -v
    python3 tools/ci/validate_static_site.py
    node --test tests/*.test.mjs
    node --check web/app.js
    node --check web/globe.js
    git diff --check

The first commands run offline Python tests, validate the four static snapshots and exercise the JavaScript selection logic. CI also tests the Docker image and a disposable PostgreSQL database. The Pages workflow refreshes automatically on schedule and after a successful push to main.

For deployment mechanics and environment setup, use the more detailed README.md. Do not publish credentials or any private Telegram/editorial configuration in the static site.
