# IntelMap Live

An English-language global intelligence workspace with a locally rendered 3D Earth, a chronological reporting wire, credited media and links to original publications. The map distinguishes publisher coverage areas from geocoded conflict and earthquake events. Its active layers use direct publisher feeds, USGS and the UCDP Candidate Events dataset; the interface does not simulate unconnected data domains. UTC timestamps distinguish publication from a source-supplied update. Geography, styles and JavaScript are served locally.

## Start on your machine

Use Python 3.10 or newer from the project directory.

```sh
python3 newsroom.py serve
```

Open **http://127.0.0.1:8765/**. The server opens with the bundled snapshot, checks its sources at startup and checks again every 15 minutes. Change the port with `--port 8874` or the interval in seconds with `--interval 300`. The newsroom requires only the Python standard library and an internet connection for updates. Some Python builds use the system curl executable for certificate verification.

Drag the 3D globe to rotate. Use its zoom and reset controls, or focus it and use the arrow keys. Select a cluster or open a report from the wire. Follow countries, regions, topics and sectors in the browser's watchlist. Returning readers can see which matching reports the desk first received since their last visit. The Media filter finds items with attachments. Presentation mode makes the globe and wire easier to show on a stream or projector. Pause freezes automatic updates in that tab.

Turn on **Seismic activity** in the Data Layers rail to explore the past seven days of USGS magnitude 4.5+ earthquakes. Teal diamonds locate epicenters. Amber circles represent the broad areas covered by news publications. Open a diamond or a catalogue entry for the event time, magnitude, depth, revision time and original bulletin. A story can link to the event with its USGS event page in `primary_url`. Multiple stories citing one primary URL share a group and keep their individual links. [USGS catalogue format](https://earthquake.usgs.gov/earthquakes/feed/v1.0/geojson.php)

**Conflict events** is on by default and maps the latest monthly UCDP Candidate records. Red triangles mark geocoded event locations. Open a marker or browse the newest event points for the date range, classification, parties, location, precision codes, source references and UCDP best/low/high fatality estimates. The event window retains up to 180 days, while the list shows its 180 most recent points. Candidate records are preliminary and may be revised in a later annual release; their monthly update is not live battlefield telemetry. The status shows the source release, latest event date and snapshot check time. UCDP data are distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); cite Hegre, Croicu, Eck and Högbladh, [“Introducing the UCDP Candidate Events Dataset”](https://doi.org/10.1177/2053168020935257), *Research & Politics* (2020). See the [UCDP download center and codebook](https://ucdp.uu.se/downloads/) for definitions and release notes.

## Publish on your host

**Python hosting.** Run the server as a persistent service behind your existing HTTPS reverse proxy. Use `python3 newsroom.py serve --host 127.0.0.1 --port 8765` on the same machine as the proxy. If your hosting platform routes requests to a container or requires an externally bound port, use `--host 0.0.0.0` with its assigned port. The server exposes only `web/`. Give the service write access to the application lock file and `web/data/`.

**Static hosting.** Set the document root to `web/` or upload its contents. Run `python3 newsroom.py refresh` periodically on a machine with Python. Sync `web/data/feed.json`, `web/data/earthquakes.json` and `web/data/conflicts.json` when they change. A partial refresh can produce usable files and return exit status 1. Deploy each as an atomic replacement so readers see the status of each source. Without a scheduled refresh, the uploaded edition stays at its displayed check time.

**GitHub Pages.** The `GitHub Pages` workflow publishes the static `web/` directory after the CI checks pass on `main`, on manual dispatch, and every 30 minutes. Source errors can leave individual snapshots stale; the workflow publishes them only after validating all three JSON files, and the page shows each source's status. The project page is published at <https://brokenbulb0.github.io/IntelMapLive/>.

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

Automatic website feeds are configured in `newsroom.py` under `SOURCES`. The live source directory links to each publisher and distinguishes the most recent feed item from the last check. It covers every continent, including direct Hindi, French and Portuguese-language feeds. The analyst desk filters by region, topic, sector, publisher, source jurisdiction, source language and date, and can narrow to feed-linked media. When a source becomes unavailable, the feed retains its last successful reports. Manually curated submissions are marked as such instead of appearing monitored. The desk is a rolling news window. Saved links to older items can eventually age out.

Foreign-language feed headlines are machine translated in the Pages refresh job when a supported model is available. The source-language headline stays in each record and can be opened in the report view. Translations are for discovery; verify names and meaning against the linked source. RSS image, audio and video attachments are linked from the publisher and are not copied or treated as licensed site media. The interface also offers a persistent light/dark theme toggle.

The Hindi Press Information Bureau RSS feed does not include publication dates. For its newest eight entries, the refresh job reads only the posted date from the linked official release page, keeps day-level precision, and does not copy that page's article text.

Conflict events are refreshed from the latest monthly UCDP Candidate CSV linked by the official download center. IntelMap stores only the recent 180-day window and the fields needed for mapping and event details, including UCDP's source references and its date and location precision codes. Those references are not necessarily direct article links. Fatality values are UCDP estimates, not independent casualty verification; event coordinates can represent administrative areas rather than exact incident sites. The current release, coverage dates and source link travel with the public snapshot. The Candidate dataset is released monthly and can be revised in the annual GED; it should not be read as real-time conflict telemetry.

Regional news comes directly from publisher feeds, including Global Voices in Latin America and West Asia and North Africa. Central banks, statistics offices and research organizations supply their own releases. All automatic sources and the USGS layer work when the newsroom runs on a local computer with internet access. The group desk below is optional.

The three Telegram sources are **Middle East Spectator**, **GeoPWatch** and **Slavyangrad**. Readers can open their public channels immediately. For individual posts the desk accepts editor-written English copy and a canonical public post link. Readers choose when to load the original Telegram embed. Primary publications can be linked directly even when discovered through Telegram. Reuters coverage can be referenced with a link and your own original editorial copy. Its text, photos and videos are licensed separately. [Telegram Post Widget](https://core.telegram.org/widgets/post) · [Telegram content terms](https://telegram.org/tos/content-licensing) · [Reuters licensing](https://reutersagency.com/license-reuters-content/)

### Use your existing private Telegram group

1. Create a dedicated bot with **@BotFather** and add it to your existing private editorial group. Ordinary group membership is sufficient for commands explicitly addressed to the bot. Set its token locally as `TELEGRAM_BOT_TOKEN`. Use the bot with one polling process.
2. Run `python3 telegram_desk.py identify`, then send `/deskid@YourBotName` in that group. The command prints the numeric IDs locally. Set them as `TELEGRAM_EDITOR_CHAT_ID` and `TELEGRAM_EDITOR_USER_ID` in the worker's environment.
3. Start `python3 telegram_desk.py listen` alongside the newsroom. On Docker run a second container from the same image with the same private editorial volume, those three environment variables and command `python telegram_desk.py listen`.
4. Forward a public post normally from one of the three channels. In the group, **reply to that forward** with `/publish@YourBotName REGION | TOPIC | Your English headline | Your English summary`. Telegram must retain the original channel attribution. An existing attributed forward also works.
5. The desk verifies the editor, group and origin, then saves the link and the editor's text. At the next refresh it appears in the public feed. To publish immediately, run `python3 newsroom.py refresh`. Repeating the command for the same original link updates that item. The console records accepted and rejected submissions.

For a region use a key in `JURISDICTIONS`, such as `MENA`, `EUROPE` or `GLOBAL`. Topics include `Economy`, `Policy`, `Society`, `Science`, `Environment` and `World`. The bot reads the new command and its referenced channel origin. It does not require your personal Telegram session. Telegram keeps undelivered bot updates for a limited period, so leave the worker running for regular use. [Telegram Bot API](https://core.telegram.org/bots/api#getupdates)

### Import a publisher record

`editorial/posts.json` is the site-managed batch. It includes a NASA report with a photograph and its credit. For a single reviewed record in the same format, run `python3 telegram_desk.py import record.json`. Imports and group commands share an atomic private inbox with room for the latest 100 records. For an update, reuse the same canonical source URL. A media entry includes its HTTPS URL, type, description, credit and licensing URL. Set `media_authorized` for material you can publish. The original remains accessible from the report.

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

Run `python3 -m unittest discover -s tests` for offline tests. GitHub Actions runs the suite on Python 3.10 and 3.13, builds the Docker image, validates the static snapshots and publishes the Pages site. Run `python3 newsroom.py refresh` to check current publisher availability. The original Streamlit dashboard (`app.py`) and Telethon collector (`telegram_listener.py`) remain in the source repository for existing local installations. The public newsroom runs independently of that stack, its SQLite database and its sessions. Cartographic assets and third-party notices are in [the globe credits](web/assets/CREDITS.md).

Original project by [Br0kenBulb](https://github.com/BrokenBulb0).
