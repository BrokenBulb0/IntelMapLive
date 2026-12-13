# IntelMap Live

An English-language global intelligence workspace with a locally rendered 3D Earth, a chronological reporting wire, on-site report details and credited media. The map distinguishes publisher coverage areas from geocoded conflict and earthquake events. Its active layers use direct publisher feeds, USGS and the UCDP Candidate Events dataset; the interface does not simulate unconnected data domains. UTC timestamps distinguish publication from a source-supplied update. Geography, styles and JavaScript are served locally.

**Continuing with another AI?** Start with [AGENTS.md](AGENTS.md) and [AI_HANDOFF.md](AI_HANDOFF.md) for project instructions, current status, known map behavior, source recommendations, and the next implementation steps.

## Start on your machine

Use Python 3.10 or newer from the project directory.

```sh
python3 newsroom.py serve
```

Open **http://127.0.0.1:8765/**. The server opens with the bundled snapshot, checks its sources at startup and checks again every 15 minutes. Change the port with `--port 8874` or the interval in seconds with `--interval 300`. The newsroom requires only the Python standard library and an internet connection for updates. Some Python builds use the system curl executable for certificate verification.

Drag the 3D globe to rotate. Use its zoom and reset controls, or focus it and use the arrow keys. Select a cluster or open a report from the wire. Follow countries, regions, topics and sectors in the browser's watchlist. Returning readers can see which matching reports the desk first received since their last visit. The Media filter finds reports with photos or videos cleared for display. Presentation mode makes the globe and wire easier to show on a stream or projector. Pause freezes automatic updates in that tab.

**Overview** leads with one headline per country or regional publisher. Pick a region, then a country, to read that country's publishers and official statements together. **Latest news** shows the chronological reporting feed. **Statements** isolates indexed national announcements. The country selector follows the origin of reporting. Filtering by Ecuador, for example, does not establish that the events described happened there. On small screens news comes first. The Map link jumps to the globe with its layer controls underneath.

Focus the globe and use `[` and `]` to move between distinct points. Enter opens the point. When several records share coordinates, expand **Browse** in the reader to select one by date and title. The search under **Browse conflict events** filters both the catalogue and the globe without changing the news filters.

Turn on **Earthquakes** in Map layers to explore the past seven days of USGS magnitude 4.5+ earthquakes. Teal diamonds locate epicenters. Amber circles represent the broad areas covered by news publications. Open a diamond or a catalogue entry for the event time, magnitude, depth, revision time and catalogue check time. A story can link to the event with its USGS event page in `primary_url`. Multiple stories citing one primary URL share a group and keep their individual links. [USGS catalogue format](https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson.php)

**Conflict events** is on by default and maps the latest monthly UCDP Candidate records. Red triangles mark geocoded event locations. Open a marker or search the event catalogue for the date range, classification, parties, location, precision codes, source references and UCDP best/low/high fatality estimates. The catalogue includes dated records from the latest monthly file that end within the past 180 days. All included events are searchable. Candidate records are preliminary and may be revised in a later annual release; their monthly update is not live battlefield telemetry. The status shows the source release, latest event date and snapshot check time. UCDP data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); cite Hegre, Croicu, Eck and Högbladh, [“Introducing the UCDP Candidate Events Dataset”](https://doi.org/10.1177/2053168020935257), *Research & Politics* (2020). See the [UCDP download center and codebook](https://ucdp.uu.se/downloads/) for definitions and release notes.

## Reading by country, briefing and history

**Countries** opens the searchable directory. Each profile separates local reports, official statements and archived UN addresses. Follow a country, filter the map to its publisher area or search the archive. A link such as `#country=EC` opens Ecuador directly.

**Briefing** shows up to five reports and three statements from the latest edition, with one selection per publisher country or regional source in each section. Choose the UTC edition day or the seven calendar days ending on that day. The default scope follows your saved preferences when available. Downloading a text copy includes publication dates, attribution and the originals of automatically translated headlines. Watchlist alerts use first collection times and a local read marker. They cover matches still present in the current feed. Preferences and alerts stay on this device.

**History** searches earlier headlines, translations and observed headline changes by country, publication day and type. `#history=EC` opens the Ecuador filter. Links to reports that rotate out of the current feed can recover the stored headline while it is retained. The rolling public file retains up to 30 days of publications, 2,000 records or 5 MB, whichever limit is reached first. Up to eight previous original titles are kept per record. The archive began with five selected editions from 9–13 December 2026 and can have gaps. It excludes full articles, attachments, UN address archives and Telegram.

**Related reports** retain their own IDs, dates and attribution. Explicit editorial links to a primary publication take priority. Automatic grouping requires matching original headlines after limited normalization, the same language, source type, publisher area and a 24-hour window. Statements remain separate. The timeline shows publication order. A match does not establish that separate sources corroborated an incident.

## Private history storage and read API

The Python server indexes the bundled edition on startup and indexes subsequent refreshes. It uses SQLite at `.intelmap/history.sqlite3` by default. Keep this file outside `web/`. To ingest an existing edition or refresh and archive once, use the corresponding command below.

```sh
python3 history_store.py ingest --data web/data
python3 newsroom.py refresh --history
```

Use `--database /private/path/history.sqlite3` with the standalone ingest command to override storage. For PostgreSQL, install `python3 -m pip install -r requirements-postgres.txt` or build with `docker build --build-arg POSTGRES=1 -t intelmap-live .`. Set `INTELMAP_DATABASE_URL` through the environment or secret store, with permissions to create the archive tables and indexes. Ingestion validates all three source snapshots in advance and writes a single transaction. It skips older editions, records check metadata and stores revisions when a record changes. The archive grows over time. Include it in your own backups and retention policy.

The Python host exposes a read-only JSON API for these public records. It has no user authentication. Restrict access at the hosting layer when appropriate. The browser on GitHub Pages uses the bounded JSON history independently.

| Request | Result |
| --- | --- |
| `GET /api/v1/history?kind=report&country=EC&limit=20` | Latest versions, including publications outside the current feed |
| `GET /api/v1/history?kind=earthquake&since=2026-12-01&q=Pacific` | Search by time and literal text |
| `GET /api/v1/history/conflict/650569` | Stored revisions for one ID, newest first |

`kind` accepts `report`, `statement`, `earthquake` or `conflict`. The two-letter `country` parameter filters publisher or issuer geography. `since` accepts an inclusive date or timezone-aware timestamp and uses publication, origin or conflict end dates. `limit` defaults to 50 and accepts 1–100. A missing record returns 404. A database outage leaves the static reader available.

## Publish on your host

**Python hosting.** Run the server as a persistent service behind your existing HTTPS reverse proxy. Use `python3 newsroom.py serve --host 127.0.0.1 --port 8765` on the same machine as the proxy. If your hosting platform routes requests to a container or requires an externally bound port, use `--host 0.0.0.0` with its assigned port. The server serves files from `web/` and the history API. Give the service write access to its lock file, `web/data/` and the private SQLite directory when used.

**Static hosting.** Set the document root to `web/` or upload its contents. Run `python3 newsroom.py refresh` and then `python3 public_history.py` periodically on a machine with Python. Sync `web/data/feed.json`, `web/data/history.json`, `web/data/earthquakes.json` and `web/data/conflicts.json` when they change. A partial refresh can produce usable files and return exit status 1. Deploy each as an atomic replacement so readers see the status of each source. Without a scheduled refresh, the uploaded edition stays at its displayed check time.

**GitHub Pages.** The `GitHub Pages` workflow publishes the static `web/` directory after the CI checks pass on `main`, on manual dispatch, and every 30 minutes. The build checks the last published edition with `python tools/ci/validate_static_site.py --restore` before refreshing. Each newer valid snapshot can replace its bundled copy independently. An older release or a less complete copy of the same UCDP release cannot displace the bundled data. After translation the workflow builds the rolling headline history and validates all four snapshots. An optional repository secret named `INTELMAP_DATABASE_URL` enables a separate PostgreSQL import on the main repository. A failed private import does not block the public edition. The project page is published at <https://brokenbulb0.github.io/IntelMapLive/>.

**Docker.** The optional image contains the public web assets, source updater and group desk. It runs as an unprivileged user.

```sh
docker build -t intelmap-live .
docker run -d --name intelmap --restart unless-stopped \
  -p 127.0.0.1:8765:8765 \
  -v intelmap-data:/srv/intelmap/web/data \
  -v intelmap-editorial:/srv/intelmap/.intelmap \
  intelmap-live
```

Back up the private `.intelmap/` directory, `editorial/posts.json`, and the public snapshot. Keep credential settings in the hosting system's secret store. The globe is bundled and works without a map account, key, CDN, or tile service.

## Sources and editorial submissions

Automatic website feeds are configured in `newsroom.py` under `SOURCES`. Reports open inside the workspace with plain-text publisher attribution, publication or revision dates and the last source check. It covers every continent, including direct Spanish, Hindi, French and Portuguese-language feeds. The analyst desk filters by region, topic, sector, publisher, source jurisdiction, source language and date, and can narrow to reports with media cleared for display. When a source becomes unavailable, the feed retains its last successful reports. Manually curated submissions are marked as such instead of appearing monitored. The desk is a rolling news window. Saved links to older items can eventually age out.

Spanish-language releases include INEC (Ecuador), Gob.pe (Peru), Cinep/Programa por la Paz (Colombia), the Chilean economy ministry, NEXciencia (Argentina) INE (Mexico), the Dominican presidency and La Moncloa (Spain). Other sources include Statistics Netherlands, the Surinamese government and the Philippine Department of Finance. Their endpoints, roles and attribution notes are in `local_publishers.py`. These feeds cover specific subjects. A single national institution cannot represent every perspective in a country.

The [Diplomatic Pulse index](https://diplomaticpulse.org/en/about/) from UN DPPA and QCRI supplies dated statement metadata. The importer requests one headline per issuer, checks the exact issuer and host against `editorial/statement-hosts.json`, and omits speech text. This integration uses the index's public search endpoint and can be interrupted by upstream changes. Sources in `local_publishers.py` and the statement index are checked hourly when scheduled builds run. Failed checks retain earlier items and their dates. Statement dates have day precision. The reader flags records over 90 days old as archives. The 195 country labels in `web/data/countries.json` support geographic attribution. Only countries with actual records appear in the picker.

The bundled 13 December 2026 edition has direct reports for 21 countries and only indexed statements for 135 more. The remaining 39 countries have an archived national address at the 81st UN General Debate as their sole record. Counts change with each edition. Archived addresses appear in the country selector and Statements with an archive label and are excluded from Latest news. The reviewed metadata in `editorial/national-addresses.json` records the speaker and dated official reference. For Dominica and Lithuania the date is the day of the address. No video or speech text is reproduced. Coverage of a government or its delegation does not imply an active local newspaper feed.

Foreign-language feed headlines are machine translated in the Pages refresh job when a supported model is available. The original headline appears first by default. In the reader, open the automatic English translation. **More filters → Show headlines in** can make English the preferred language on this device. Whenever a translation is shown first the original remains available inside the report. Translations are for discovery; compare names and meaning with the original headline in the report. Source URLs and feed attachment metadata remain in the snapshots for provenance. The reader interface presents the news without outbound links. The interface also offers a persistent light/dark theme toggle.

The Hindi Press Information Bureau RSS feed does not include publication dates. For its newest eight entries, the refresh job reads only the posted date from the linked official release page, keeps day-level precision, and does not copy that page's article text.

Conflict events are refreshed from the latest monthly UCDP Candidate CSV linked by the official download center. IntelMap stores only the recent 180-day window and the fields needed for mapping and event details, including UCDP's source references and its date and location precision codes. Those references are not necessarily direct article links. Fatality values are UCDP estimates, not independent casualty verification; event coordinates can represent administrative areas rather than exact incident sites. The current release, coverage dates and source link travel with the public snapshot. The Candidate dataset is released monthly and can be revised in the annual GED; it should not be read as real-time conflict telemetry.

Regional news comes directly from publisher feeds, including Global Voices in Latin America and West Asia and North Africa. Central banks, statistics offices and research organizations supply their own releases. All automatic sources and the USGS layer work when the newsroom runs on a local computer with internet access. The group desk below is optional.

### Private Telegram clippings

The optional group collector keeps Telegram submissions in the private editorial inbox. The newsroom excludes these records from public reports, grouped coverage and source metadata. To publish a reviewed story discovered through a private clipping, submit a publisher record using the direct publication and editorial text.

### Import a publisher record

`editorial/posts.json` is the site-managed batch. It includes a NASA report with a photograph and its credit. For a single reviewed record in the same format, run `python3 telegram_desk.py import record.json`. Imports and group commands share an atomic private inbox with room for the latest 100 records. For an update, reuse the same canonical source URL. A media entry includes its HTTPS URL, type, description, credit and licensing URL. Set `media_authorized` for material you can publish. The public report displays the approved media with its credit and terms.

### Translate publisher-supplied articles

The optional editor tool runs OPUS-MT locally on a CPU using Node.js 20 or later. Set up its locked dependencies once:

```sh
cd tools/translation
npm ci
cd ../..
```

Prepare one publisher draft with `kind: "publisher"`, `source_name`, the direct HTTPS publication `url`, its ISO-8601 `published_at`, `jurisdiction`, `topic`, `original_language` (`ar`, `es`, `fr`, `hi`, `ja`, `ko`, `pt`, `ru` or `zh`), `original_title`, and `original_summary`. Set `translation_authorized: true` when the supplied material is cleared for translation and commercial publication.

```sh
node tools/translation/translate.mjs publisher-draft.json > translated-draft.json
# Review the translation, especially names, amounts and dates, before import.
python3 telegram_desk.py import translated-draft.json
python3 newsroom.py refresh
```

On first use, the tool downloads the selected free model. Inference runs locally. Set `INTELMAP_MODEL_CACHE` to a persistent model directory if desired. After the model is cached, `INTELMAP_TRANSLATION_OFFLINE=1` disables model downloads. The public report identifies the translation and retains the original text. Pages translates feed headlines only; this avoids importing article text into the public snapshot. [OPUS-MT models](https://huggingface.co/models?search=Xenova%2Fopus-mt) · [Transformers.js](https://github.com/huggingface/transformers.js)

## Verification and project history

Run `python3 -m unittest discover -s tests`, `node --test tests/*.test.mjs` (Node 22) and `python3 tools/ci/validate_static_site.py` for offline verification. GitHub Actions also tests the history store with a disposable PostgreSQL 17 database, runs Python 3.10 and 3.13, checks the browser modules, builds the Docker image and exercises ingestion and the API inside the offline container. Run `python3 newsroom.py refresh` to check current publisher availability. The original Streamlit dashboard (`app.py`) and Telethon collector (`telegram_listener.py`) remain in the source repository for existing local installations. The public newsroom runs independently of that stack, its SQLite database and its sessions. Cartographic assets and third-party notices are in [the globe credits](web/assets/CREDITS.md).

Original project by [Br0kenBulb](https://github.com/BrokenBulb0).
