"""Maintain and serve the public newsroom, independently of the legacy listener."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from functools import partial
import hashlib
from html.parser import HTMLParser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
import os
from pathlib import Path
import re
import ssl
import subprocess
import tempfile
import threading
from urllib.error import URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
from earthquakes import earthquake_snapshot
import national
from local_publishers import LOCAL_PUBLISHERS
from story_groups import group_reports

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
FEED = WEB / "data/feed.json"
EDITORIAL = ROOT / "editorial/posts.json"
MAX_BYTES = 2_000_000
PER_SOURCE = 8
USER_AGENT = "IntelMapLive-Newsroom/1.0 (public news feed reader)"
LOG = logging.getLogger("newsroom")

# These markers indicate the jurisdiction of a publication, never an incident location.
JURISDICTIONS = {
    "US": ("United States", "North America", 39, -99),
    "CA": ("Canada", "North America", 58, -103),
    "GB": ("United Kingdom", "Europe", 55, -3),
    "EU": ("Euro area", "Europe", 50, 10),
    "AU": ("Australia", "Oceania", -25, 134),
    "FJ": ("Fiji", "Oceania", -18, 178),
    "JP": ("Japan", "Asia", 37, 138),
    "IN": ("India", "Asia", 22, 79),
    "CN": ("China", "Asia", 35, 104),
    "BR": ("Brazil", "South America", -10, -52),
    "ZA": ("South Africa", "Africa", -29, 25),
    "NZ": ("New Zealand", "Oceania", -41, 174),
    "LATAM": ("Latin America", "Latin America", -10, -67),
    "MENA": ("Middle East and North Africa", "Middle East and North Africa", 30, 35),
    "MIDEAST": ("Middle East", "Middle East", 30, 40),
    "AFRICA": ("Africa", "Africa", 0, 20),
    "EUROPE": ("Europe", "Europe", 54, 16),
    "GLOBAL": ("Global", "Global", None, None),
}
JURISDICTIONS.update({code: (row["name"], row["region"], row["latitude"], row["longitude"])
                      for code, row in national.COUNTRIES.items()})

@dataclass(frozen=True)
class Source:
    id: str
    name: str
    feed: str
    url: str
    jurisdiction: str
    topic: str
    hosts: tuple
    kind: str = "official"
    calendar_date_format: str = ""
    language: str = "en"


UN_RSS = "https://news.un.org/feed/subscribe/en/news"
UN_SECTIONS = {"un-aid": ("humanitarian-aid", "Humanitarian aid"),
               "un-peace": ("peace-and-security", "Peace and security")}
UN_REGIONS = {"AFRICA": "africa", "MIDEAST": "middle-east", "EUROPE": "europe"}
LOCAL = {item["id"]: item for item in LOCAL_PUBLISHERS}

SOURCES = (
    Source(national.SOURCE_ID, "Diplomatic Pulse", national.INDEX, national.ABOUT, "GLOBAL",
           "Diplomacy", tuple(sorted(set(national.HOSTS.values()))), language="mul"),
    *(Source(row["id"], row["name"], row["feed"], row["url"], row["jurisdiction"],
             row["topic"], row["hosts"], kind=row["kind"], language=row["language"]) for row in LOCAL_PUBLISHERS),
    *(Source(key, "UN News · " + topic, f"{UN_RSS}/topic/{slug}/feed/rss.xml",
             f"https://news.un.org/en/news/topic/{slug}", "GLOBAL", topic, ("news.un.org",), "publisher")
      for key, (slug, topic) in UN_SECTIONS.items()),
    Source("fed", "Federal Reserve", "https://www.federalreserve.gov/feeds/press_monetary.xml",
           "https://www.federalreserve.gov/monetarypolicy.htm", "US", "Policy", ("www.federalreserve.gov",)),
    Source("faa", "Federal Aviation Administration", "https://www.faa.gov/newsroom/press_releases/rss",
           "https://www.faa.gov/newsroom/press_releases", "US", "Civil aviation", ("www.faa.gov",),
           calendar_date_format="%B %d, %Y"),
    Source("ecb", "European Central Bank", "https://www.ecb.europa.eu/rss/statpress.html",
           "https://www.ecb.europa.eu/press/stats/html/index.en.html", "EU", "Economy", ("www.ecb.europa.eu",)),
    Source("statcan", "Statistics Canada", "https://www150.statcan.gc.ca/n1/rss/dai-quo/36-eng.atom",
           "https://www.statcan.gc.ca/en/sc/rss", "CA", "Economy", ("www.statcan.gc.ca", "www150.statcan.gc.ca")),
    Source("ons", "Office for National Statistics",
           "https://www.ons.gov.uk/releasecalendar?release-type=type-published&sort=date-newest&rss=",
           "https://www.ons.gov.uk/releasecalendar?release-type=type-published", "GB", "Society", ("www.ons.gov.uk",)),
    Source("rba", "Reserve Bank of Australia", "https://www.rba.gov.au/rss/rss-cb-media-releases.xml",
           "https://www.rba.gov.au/media-releases/", "AU", "Policy", ("www.rba.gov.au",)),
    Source("boj", "Bank of Japan", "https://www.boj.or.jp/en/rss/whatsnew.xml",
           "https://www.boj.or.jp/en/whatsnew/", "JP", "Economy", ("www.boj.or.jp",)),
    Source("pesquisa-fapesp", "Pesquisa FAPESP", "https://revistapesquisa.fapesp.br/en/feed/",
           "https://revistapesquisa.fapesp.br/en/", "BR", "Science", ("revistapesquisa.fapesp.br",), "publisher"),
    Source("nrf-za", "National Research Foundation of South Africa", "https://www.nrf.ac.za/feed/",
           "https://www.nrf.ac.za/", "ZA", "Science", ("www.nrf.ac.za",)),
    Source("erf-forum", "Economic Research Forum · The Forum", "https://theforum.erf.org.eg/feed/",
           "https://theforum.erf.org.eg/", "MENA", "Economy", ("theforum.erf.org.eg",), "publisher"),
    Source("rbf", "Reserve Bank of Fiji", "https://www.rbf.gov.fj/feed/",
           "https://www.rbf.gov.fj/", "FJ", "Economy", ("www.rbf.gov.fj",)),
    Source("gv-latam", "Global Voices · Latin America", "https://globalvoices.org/-/world/latin-america/feed/",
           "https://globalvoices.org/-/world/latin-america/", "LATAM", "World", ("globalvoices.org",), "publisher"),
    Source("gv-mena", "Global Voices · West Asia & North Africa",
           "https://globalvoices.org/-/world/middle-east-north-africa/feed/",
           "https://globalvoices.org/-/world/middle-east-north-africa/", "MENA", "World",
           ("globalvoices.org",), "publisher"),
    Source("africanews-fr", "Africanews · Afrique en français", "https://fr.africanews.com/feed/rss",
           "https://www.africanews.com/page/widgets/", "AFRICA", "World", ("fr.africanews.com",),
           "publisher", language="fr"),
    Source("canada-gac", "Global Affairs Canada", "https://api.io.canada.ca/io-server/gc/news/en/v2?atomtitle=Global+Affairs+Canada+news+releases&dept=departmentofforeignaffairstradeanddevelopment&format=atom&orderBy=desc&pick=50&publishedDate%3E=2015-01-01&sort=publishedDate&type=newsreleases",
           "https://international.canada.ca/en/global-affairs/news/rss", "CA", "World",
           ("www.canada.ca", "international.canada.ca", "www.international.gc.ca")),
    Source("pib-hi", "Press Information Bureau · Hindi", "https://pib.gov.in/RssMain.aspx?ModId=6&Lang=2&Regid=3",
           "https://www.pib.gov.in/ViewRss.aspx?lang=2&reg=3", "IN", "Policy",
           ("pib.gov.in", "www.pib.gov.in", "archive.pib.gov.in", "static.pib.gov.in"), language="hi"),
    Source("agencia-brasil", "Agência Brasil", "https://agenciabrasil.ebc.com.br/rss/ultimasnoticias/feed.xml",
           "https://agenciabrasil.ebc.com.br/feed/", "BR", "World", ("agenciabrasil.ebc.com.br",),
           "publisher", language="pt"),
    Source("beehive-nz", "Beehive · New Zealand Government", "https://www.beehive.govt.nz/rss.xml",
           "https://www.beehive.govt.nz/feeds", "NZ", "Policy", ("www.beehive.govt.nz",)),
)
CHANNELS = {"Middle_East_Spectator": "Middle East Spectator", "GeoPWatch": "GeoPWatch", "Slavyangrad": "Slavyangrad"}
TOPICS = {"Economy", "Policy", "Society", "Science", "Environment", "World"}


def utc_string(value):
    return value.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_date(text):
    try:
        stamp = datetime.fromisoformat(text.strip().replace("Z", "+00:00"))
    except ValueError:
        # Some RSS feeds use an ISO offset at the end of an RFC 822 date.
        stamp = parsedate_to_datetime(re.sub(r" ([+-]\d{2}):(\d{2})\s*$", r" \1\2", text))
    if stamp is None or stamp.tzinfo is None:
        raise ValueError("Publication time needs a timezone")
    return utc_string(stamp)


def download(url, max_bytes=MAX_BYTES):
    if type(max_bytes) is not int or not 1 <= max_bytes <= 25_000_000:
        raise ValueError("Invalid download size limit")
    request = Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/atom+xml, application/rss+xml, application/xml, application/geo+json, application/json, */*;q=0.5"})
    try:
        with urlopen(request, timeout=45 if max_bytes > MAX_BYTES else 15) as reply:
            if urlsplit(reply.geturl()).scheme != "https":
                raise ValueError("Insecure feed redirect")
            data = reply.read(max_bytes + 1)
    except URLError as error:
        if not isinstance(error.reason, ssl.SSLCertVerificationError):
            raise
        # Some Python distributions lack system CAs. curl still verifies the peer.
        result = subprocess.run(["curl", "--disable", "--fail", "--silent", "--show-error", "--location",
                                 "--proto", "=https", "--proto-redir", "=https", "--max-time", "20",
                                 "--max-filesize", str(max_bytes), "--user-agent", USER_AGENT, url],
                                capture_output=True, check=True, timeout=25)
        data = result.stdout
    if len(data) > max_bytes:
        raise ValueError("Feed exceeds size limit")
    return data


class PlainText(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)


def element_text(node, key):
    child = node.find("{*}" + key)
    if child is None:
        return ""
    parser = PlainText()
    parser.feed(" ".join(child.itertext()))
    parser.close()
    return " ".join(" ".join(parser.parts).split())


def media_feed_links(node):
    """Keep feed attachments as links; an RSS enclosure is not a reuse licence."""
    found = {}
    media_namespace = "{http://search.yahoo.com/mrss/}"
    for child in node.iter():
        tag = child.tag if isinstance(child.tag, str) else ""
        is_media = tag.startswith(media_namespace)
        name = tag.rsplit("}", 1)[-1].lower()
        if name != "enclosure" and not (is_media and name in ("content", "thumbnail")) and not (name == "link" and child.get("rel") == "enclosure"):
            continue
        raw_url = child.get("url") or child.get("href")
        if not raw_url:
            continue
        try:
            url = public_url(raw_url)
        except ValueError:
            continue
        media_type = (child.get("type") or "").lower()
        medium = (child.get("medium") or "").lower()
        path = urlsplit(url).path.lower()
        kind = ("image" if media_type.startswith("image/") or medium == "image" or re.search(r"\.(?:avif|gif|jpe?g|png|webp)$", path)
                else "video" if media_type.startswith("video/") or medium == "video" or re.search(r"\.(?:m3u8|mp4|mov|webm)$", path)
                else "audio" if media_type.startswith("audio/") or re.search(r"\.(?:m4a|mp3|ogg|wav)$", path) else "media")
        found.setdefault(url, {"kind": kind, "url": url, "title": (child.get("title") or "").strip()[:200]})
    return list(found.values())[:4]


def pib_release_date(url):
    """The Hindi PIB RSS omits dates; read only the publication date from its linked release page."""
    match = re.search(r"[?&]PRID=(\d+)(?:&|$)", url, re.IGNORECASE)
    if not match:
        raise ValueError("Hindi PIB release link is missing its publication ID")
    page_url = f"https://www.pib.gov.in/PressReleasePage.aspx?PRID={match[1]}&lang=1&reg=3"
    parser = PlainText()
    parser.feed(download(page_url).decode("utf-8", errors="replace"))
    parser.close()
    text = " ".join(" ".join(parser.parts).split())
    found = re.search(r"(?:Posted\s+On|प्रविष्टि\s+तिथि)\s*:?\s*(\d{1,2}\s+[A-Za-z]{3}\s+\d{4})\b", text, re.IGNORECASE)
    if not found:
        raise ValueError("Hindi PIB release page has no recognizable publication date")
    return datetime.strptime(found[1].title(), "%d %b %Y").date().isoformat()


ADMIN_NOTICE = re.compile(
    r"^\s*(?:rfq|rfi|rfp)(?:[-#/ ]|$)|\b(?:rfq|rfi|rfp)\s+\d{4}[/-]\d{2}\b"
    r"|^\s*(?:invitation to bid|request for quotation|quotation invitation)\b"
    r"|\btender\s+(?:result|notice|award)\b|\bcompulsory briefing\b|\bquotation closing date\b",
    re.IGNORECASE,
)


def public_url(value):
    if not isinstance(value, str) or not value or re.search(r"[\s\\\x00-\x1f]", value):
        raise ValueError("Expected HTTPS URL")
    parts = urlsplit(value)
    if parts.scheme != "https" or not parts.hostname or parts.username or parts.password or parts.port not in (None, 443):
        raise ValueError("Expected public HTTPS URL")
    return urlunsplit(("https", parts.netloc.lower(), parts.path, parts.query, ""))


def story(url, source_id, source_name, kind, title, summary, published_at, jurisdiction, topic,
          time_basis="published", language="en"):
    label, region, lat, lon = JURISDICTIONS[jurisdiction]
    return {"id": hashlib.sha256(url.encode()).hexdigest()[:20], "title": title, "summary": summary,
            "url": url, "published_at": published_at, "time_basis": time_basis, "source_id": source_id,
            "source_name": source_name, "kind": kind, "topic": topic, "region": region, "location_label": label,
            "country_code": jurisdiction if len(jurisdiction) == 2 and jurisdiction != "EU" else None,
            "latitude": lat, "longitude": lon, "language": language, "translated": False, "media": []}


# Literal industry terms keep the filter tied to the published headline and summary.
SECTOR_PATTERNS = {
    "Finance": r"\b(bank(s|ing)?|monetary|inflation|interest rates?|financial)\b",
    "Energy": r"\b(energy|electricity|crude oil|natural gas|petroleum)\b",
    "Agriculture": r"\b(agricultur\w*|farming|crops?|livestock)\b",
    "Technology": r"\b(semiconductors?|software|computing|artificial intelligence)\b",
    "Transport": r"\b(transport(ation)?|shipping|railways?|aviation|airlines?)\b",
    "Health": r"\b(health(care)?|medical|hospitals?|pharmaceuticals?)\b",
    "Construction": r"\b(construction|housing|real estate)\b",
}


def un_article_url(node):
    for key in ("guid", "link"):
        raw = (node.findtext("{*}" + key) or "").strip()
        match = re.fullmatch(r"https://news\.un\.org/(?:feed/view/)?(en/story/\d{4}/\d{2}/\d+)/?", raw)
        if match:
            return "https://news.un.org/" + match[1]
    raise ValueError("Expected an English UN News story")


def un_regional_articles(slug):
    root = ET.fromstring(download(f"{UN_RSS}/region/{slug}/feed/rss.xml"))
    urls = set()
    for node in root.iterfind(".//{*}item"):
        try:
            urls.add(un_article_url(node))
        except ValueError:
            continue
    return urls


def read_official(source, checked_at):
    if source.id == national.SOURCE_ID:
        statements = national.read(download(national.query_url(checked_at)), checked_at, public_url)
        result = []
        for code, (day, title, url, language) in statements.items():
            entry = story(url, source.id, source.name, source.kind, title, "", day, code, source.topic,
                          language=language)
            entry.update(time_precision="day", report_type="statement", issuer=national.COUNTRIES[code]["name"],
                         issuer_host=national.HOSTS[code], collected_at=checked_at)
            result.append(entry)
        return result
    root = ET.fromstring(download(source.feed).lstrip())
    records = {}
    nodes = list(root.iterfind(".//{*}item")) + list(root.iterfind(".//{*}entry"))
    for index, node in enumerate(nodes):
        # PIB's RSS has no dates, so its fallback reads each linked release page.
        # Cap those requests to the newest eight feed entries per scheduled refresh.
        if source.id == "pib-hi" and index >= PER_SOURCE:
            break
        title = element_text(node, "title")
        link = node.find("{*}link")
        if link is None or not title or len(title) > 512:
            continue
        date = element_text(node, "pubDate") or element_text(node, "published") or element_text(node, "date")
        time_basis = "published" if date else "source_updated"
        try:
            url = link.get("href") or (link.text or "").strip()
            if source.id in UN_SECTIONS:
                url = un_article_url(node)
            # These official feeds still publish HTTP URLs for HTTPS pages.
            if source.id == "boj" and url.startswith("http://www.boj.or.jp/"):
                url = "https://" + url.removeprefix("http://")
            if source.id == "africanews-fr" and url.startswith("http://fr.africanews.com/"):
                url = "https://" + url.removeprefix("http://")
            url = public_url(url)
            raw_date = date or element_text(node, "updated")
            if source.id == "pib-hi" and not raw_date:
                published = pib_release_date(url)
                time_basis = "published"
            else:
                try:
                    published = parse_date(raw_date)
                except ValueError:
                    if not source.calendar_date_format:
                        raise
                    published = datetime.strptime(raw_date, source.calendar_date_format).date().isoformat()
            if urlsplit(url).hostname not in source.hosts or published > checked_at:
                continue
        except (ValueError, TypeError, OverflowError):
            continue
        # Administrative procurement notices are not useful items in this analyst wire.
        if ADMIN_NOTICE.search(title):
            continue
        # Independent publications contribute headline references to their own articles.
        summary = ""
        if source.kind == "official" and source.language == "en" and source.id not in LOCAL:
            summary = element_text(node, "description") or element_text(node, "summary")
        if summary.casefold() == title.casefold():
            summary = ""
        entry = story(url, source.id, source.name, source.kind, title, summary, published,
                      source.jurisdiction, source.topic, time_basis, source.language)
        if source.id in LOCAL:
            publisher = LOCAL[source.id]
            entry.update(role=publisher["role"], license=publisher["license"], terms_url=publisher["terms"],
                         author=element_text(node, "creator").split("@", 1)[0].strip()[:160])
        entry["media_links"] = media_feed_links(node)
        if len(published) == 10:
            entry["time_precision"] = "day"
        if url not in records or published > records[url]["published_at"]:
            records[url] = entry
        if source.id == "pib-hi" and len(records) >= PER_SOURCE:
            break
    if not records:
        raise ValueError("No dated reports on publisher domains")
    return sorted(records.values(), key=lambda r: (r["published_at"], r["id"]), reverse=True)[:PER_SOURCE]


def required_text(record, key, limit):
    value = record.get(key)
    if not isinstance(value, str) or not value.strip() or len(value) > limit:
        raise ValueError(f"Missing or invalid {key}")
    return value.strip()


def editorial_story(record):
    if not isinstance(record, dict):
        raise ValueError("Expected an editorial post object")
    url = public_url(record.get("url"))
    parts = urlsplit(url)
    kind = record.get("kind")
    jurisdiction = record.get("jurisdiction")
    topic = record.get("topic")
    if jurisdiction not in JURISDICTIONS or topic not in TOPICS or record.get("language") != "en":
        raise ValueError("Invalid jurisdiction, topic or English publication language")
    description = {}
    if kind == "telegram":
        handle, _, post = parts.path.strip("/").partition("/")
        handles = {key.lower(): key for key in CHANNELS}
        handle = handles.get(handle.lower())
        if parts.hostname != "t.me" or not handle or not re.fullmatch(r"[1-9]\d*", post) or parts.query:
            raise ValueError("Expected an approved public Telegram post")
        if any(key in record for key in ("media", "original_title", "original_summary", "original_language", "translated")):
            raise ValueError("Telegram entries accept original editorial text and official post links")
        url = f"https://t.me/{handle}/{post}"
        name = CHANNELS[handle]
        source_id = "tg-" + handle.lower()
        description["embed_url"] = url
    elif kind == "publisher":
        domains = ("t.me", "telegram.me", "telegram.org", "telegram.dog", "telegra.ph")
        if any(parts.hostname == host or parts.hostname.endswith("." + host) for host in domains):
            raise ValueError("Publisher submissions require a direct publisher source")
        name = required_text(record, "source_name", 100)
        source_id = "publisher-" + hashlib.sha256(parts.hostname.encode()).hexdigest()[:10]
        if record.get("translated"):
            if record.get("translated") is not True or record.get("translation_authorized") is not True:
                raise ValueError("Translated publisher text requires translation rights")
            language = required_text(record, "original_language", 40)
            description.update(translated=True, original_language=language,
                               original_title=required_text(record, "original_title", 500),
                               original_summary=required_text(record, "original_summary", 5000))
        media = record.get("media", [])
        if not isinstance(media, list) or len(media) > 4 or (media and record.get("media_authorized") is not True):
            raise ValueError("Expected up to four rights-cleared media assets")
        description["media"] = []
        for asset in media:
            if not isinstance(asset, dict) or asset.get("kind") not in ("image", "video"):
                raise ValueError("Expected a publisher image or video")
            description["media"].append({"kind": asset["kind"], "url": public_url(asset.get("url")),
                                         "license_url": public_url(asset.get("license_url")),
                                         "credit": required_text(asset, "credit", 300), "alt": required_text(asset, "alt", 500)})
    else:
        raise ValueError("Unknown editorial source kind")
    item = story(url, source_id, name, kind, required_text(record, "title", 500), required_text(record, "summary", 5000),
                 parse_date(required_text(record, "published_at", 50)), jurisdiction, topic)
    item.update(description)
    if record.get("primary_url"):
        item["primary_url"] = public_url(record["primary_url"])
    return item


def read_editorial(path, checked_at):
    if not path.exists():
        return []
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, list) or len(records) > 100:
        raise ValueError("Expected a list of at most 100 editorial posts")
    result = {}
    for index, record in enumerate(records):
        # Older private inboxes can contain Telegram submissions. Only publisher
        # records are eligible for the public edition.
        if isinstance(record, dict) and record.get("kind") == "telegram":
            continue
        try:
            item = editorial_story(record)
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"Editorial post {index + 1}: {error}") from error
        if item["id"] in result:
            raise ValueError(f"Duplicate editorial post at row {index + 1}")
        if item["published_at"] <= checked_at:
            result[item["id"]] = item
    return list(result.values())


def build_snapshot(previous, editorial, checked_at, archive=None):
    prior_sources = {src["id"]: src for src in previous.get("sources", [])}
    prior_items = {}
    for parent in previous.get("items", []):
        for entry in [parent, *parent.get("coverage", [])]:
            prior_items[entry["id"]] = {k: v for k, v in entry.items()
                                       if k not in ("coverage", "coverage_updated_at", "group_method")}
    items = {}
    sources = []
    un_stories = {}
    # Source order is fixed. Return at most PER_SOURCE from each automatic feed.
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        futures = []
        for src in SOURCES:
            prior = prior_sources.get(src.id, {})
            if src.id in LOCAL or src.id == national.SOURCE_ID:
                last = prior.get("checked_at")
                if last and prior.get("status") == "ok" and 0 <= (
                        datetime.fromisoformat(checked_at.replace("Z", "+00:00")) -
                        datetime.fromisoformat(last.replace("Z", "+00:00"))).total_seconds() < 3600:
                    retained = [item for item in prior_items.values() if item["source_id"] == src.id]
                    if retained:
                        items.update((item["id"], item) for item in retained)
                        sources.append(prior)
                        continue
            futures.append((src, pool.submit(read_official, src, checked_at)))
        regional_futures = {}
        if any(src.id in UN_SECTIONS for src in SOURCES):
            regional_futures = {code: pool.submit(un_regional_articles, slug) for code, slug in UN_REGIONS.items()}
        for src, future in futures:
            try:
                rows = future.result()
                if src.id == national.SOURCE_ID:
                    rows = national.preserve_missing(rows, prior_items.values())
                updated = checked_at
                status = "ok"
            except (OSError, ValueError, ET.ParseError, subprocess.SubprocessError) as error:
                LOG.warning("Failed to refresh %s: %s", src.name, error)
                rows = [r for r in prior_items.values()
                        if (r["source_id"] == src.id or src.id in r.get("edition_ids", []))
                        and not ADMIN_NOTICE.search(r.get("title", ""))]
                updated = prior_sources.get(src.id, {}).get("updated_at")
                status = "stale" if rows else "unavailable"
            carried = []
            for row in rows:
                old = prior_items.get(row["id"], {})
                if (old.get("translated") is True and len(old.get("title", "")) <= 500
                        and old.get("original_language") == row.get("language")
                        and old.get("original_title") == row.get("title")):
                    row = row.copy()
                    for key in ("title", "translated", "original_title", "original_language", "translation_model"):
                        if key in old:
                            row[key] = old[key]
                carried.append(row)
            rows = carried
            latest_item_at = max((row["published_at"] for row in rows), default=None)
            sources.append({"id": src.id, "name": src.name, "url": src.url, "kind": src.kind,
                            "language": src.language, "status": status, "checked_at": checked_at,
                            "updated_at": updated, "latest_item_at": latest_item_at})
            if src.id in LOCAL or src.id == national.SOURCE_ID:
                sources[-1]["cadence"] = "Hourly when scheduled checks succeed"
            if src.id in UN_SECTIONS:
                for row in rows:
                    un_stories.setdefault(row["id"], {})[src.id] = (row, status)
            else:
                items.update((r["id"], r) for r in rows)
        region_urls = {}
        for code, future in regional_futures.items():
            try:
                region_urls[code] = future.result()
            except (OSError, ValueError, ET.ParseError, subprocess.SubprocessError) as error:
                LOG.warning("UN News region index %s unavailable: %s", code, error)
    for story_id, editions in un_stories.items():
        # All editions link to the same UN article. Prefer fresh text if one edition failed.
        row = next((r for r, status in editions.values() if status == "ok"), next(iter(editions.values()))[0]).copy()
        row["source_id"], row["source_name"] = "un-news", "UN News"
        row["edition_ids"] = sorted(editions)
        row["topics"] = [UN_SECTIONS[key][1] for key in row["edition_ids"]]
        row["topic"] = row["topics"][0]
        # A previous, explicit regional attribution survives a rolling index or an outage.
        codes = set(prior_items.get(story_id, {}).get("un_region_codes", [])) & UN_REGIONS.keys()
        codes.update(code for code, urls in region_urls.items() if row["url"] in urls)
        row["un_region_codes"] = sorted(codes)
        row["regions"] = [JURISDICTIONS[code][1] for code in row["un_region_codes"]]
        if len(codes) == 1:
            row["location_label"], row["region"], row["latitude"], row["longitude"] = JURISDICTIONS[row["un_region_codes"][0]]
        else:
            row["location_label"] = ", ".join(row["regions"]) or "Global"
            row["region"] = "Multiple regions" if codes else "Global"
            row["latitude"] = row["longitude"] = None
        items[story_id] = row
    last_success = max((s["updated_at"] for s in sources if s["updated_at"]), default=None)
    curated_sources = {}
    if archive is not None and archive.exists():
        for code, address in national.addresses(archive, checked_at):
            name = national.COUNTRIES[code]["name"]
            publisher = {"SR": "Government of Suriname", "MY": "Ministry of Foreign Affairs of Malaysia"}.get(code, "United Nations")
            source_id = national.ARCHIVE_ID + "-" + urlsplit(address["url"]).hostname
            row = story(address["url"], source_id, publisher, "official",
                        f"{name} at the 81st UN General Debate",
                        f'{address["speaker"]} ({address["role"]}) represented {name} at the General Assembly.',
                        address["published_at"], code, "Diplomacy",
                        time_basis="statement_date" if code in ("LT", "DM") else "published")
            row.update(time_precision="day", report_type="statement", archive=True, issuer=name,
                       role="National delegation to the UN General Assembly")
            items[row["id"]] = row
            curated_sources[source_id] = {
                "id": source_id, "name": publisher, "kind": "official",
                "url": "https://" + urlsplit(address["url"]).hostname, "status": "curated",
                "cadence": "Reviewed archive from September 2026"}
    for item in editorial:
        if item["kind"] != "publisher":
            continue
        items[item["id"]] = item
        source_id = item["source_id"]
        if source_id not in curated_sources:
            home = "https://" + urlsplit(item["url"]).netloc
            curated_sources[source_id] = {"id": source_id, "name": item["source_name"], "kind": item["kind"],
                                          "url": home, "status": "curated"}
    groups = {}
    for item in items.values():
        old = prior_items.get(item["id"])
        item["first_seen_at"] = (old.get("first_seen_at") or previous.get("checked_at") or checked_at) if old else checked_at
        copy = item["title"] + " " + item["summary"]
        item["sectors"] = [sector for sector, pattern in SECTOR_PATTERNS.items() if re.search(pattern, copy, re.I)]
        groups.setdefault(item.get("primary_url") or item["url"], []).append(item)
    stories = []
    for primary_url, members in groups.items():
        members.sort(key=lambda row: (row["published_at"], row["id"]), reverse=True)
        lead = next((r for r in members if r["url"] == primary_url), members[0])
        if len(members) > 1:
            lead["coverage"] = [r for r in members if r is not lead]
            lead["coverage_updated_at"] = members[0]["published_at"]
        stories.append(lead)
    stories = group_reports(stories)
    stories.sort(key=lambda r: (r.get("coverage_updated_at", r["published_at"]), r["id"]), reverse=True)
    return {"version": 1, "updated_at": last_success, "checked_at": checked_at,
            "sources": sources + list(curated_sources.values()),
            "items": stories}


@contextmanager
def writer_lock(directory):
    # The lock is outside the public directory, so a simultaneous CLI and worker refresh serialize.
    with (directory / ".newsroom.lock").open("a+b") as handle:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl
            fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def write_snapshot(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as output:
            tmp = Path(output.name)
            json.dump(data, output, ensure_ascii=False, indent=2, allow_nan=False)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        tmp.chmod(0o644)
        os.replace(tmp, path)
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def read_snapshot(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def refresh():
    with writer_lock(ROOT):
        checked = utc_string(datetime.now(timezone.utc))
        quake_path = FEED.with_name("earthquakes.json")
        conflict_path = FEED.with_name("conflicts.json")
        from conflicts import conflict_snapshot
        with ThreadPoolExecutor(max_workers=2) as pool:
            quakes = pool.submit(earthquake_snapshot, read_snapshot(quake_path), checked, download)
            conflict = pool.submit(conflict_snapshot, read_snapshot(conflict_path), checked, download)
            try:
                curated = read_editorial(EDITORIAL, checked)
                curated += read_editorial(ROOT / ".intelmap" / "telegram-posts.json", checked)
                manifest = build_snapshot(read_snapshot(FEED), curated, checked, ROOT / "editorial/national-addresses.json")
                write_snapshot(FEED, manifest)
            finally:
                catalogue = quakes.result()
                write_snapshot(quake_path, catalogue)
                conflicts = conflict.result()
                write_snapshot(conflict_path, conflicts)
    for source in manifest["sources"]:
        LOG.info("%s: %s", source["name"], source["status"])
    LOG.info("%s stories, %s USGS earthquakes (%s)", len(manifest["items"]), len(catalogue["items"]), catalogue["status"])
    LOG.info("%s recent UCDP conflict events (%s, release %s)", len(conflicts["items"]), conflicts["status"], conflicts["release_version"] or "unknown")
    return (all(src["status"] in {"ok", "curated"} for src in manifest["sources"])
            and catalogue["status"] == "ok" and conflicts["status"] == "ok")


class SiteHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if not self.path.startswith("/api/"):
            return super().do_GET()
        from history_api import get_response
        status, payload = get_response(self.path)
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def list_directory(self, path):
        self.send_error(404)
        return None

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()


def index_edition():
    """Never take the static reader offline because an archive is unavailable."""
    success = True
    try:
        import public_history
        public_history.update(FEED.parent)
    except Exception as error:
        success = False
        LOG.error("Keeping previous public history (%s)", type(error).__name__)
    try:
        import history_store
        LOG.info("Historical revisions added %s", history_store.ingest(FEED.parent))
    except Exception as error:
        # A driver error can include connection credentials.
        LOG.error("Could not store this edition (%s)", type(error).__name__)
        return False
    return success


def serve(args):
    stop = threading.Event()
    def update():
        index_edition()
        while not stop.is_set():
            try:
                refresh()
                index_edition()
            except (OSError, ValueError) as error:
                LOG.error("Snapshot refresh failed: %s", error)
            stop.wait(args.interval)
    with ThreadingHTTPServer((args.host, args.port), partial(SiteHandler, directory=str(WEB))) as server:
        LOG.info("Serving on http://%s:%s", args.host, server.server_port)
        threading.Thread(target=update, daemon=True).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            stop.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    refresh_parser = sub.add_parser("refresh", help="Refresh the public JSON snapshot")
    refresh_parser.add_argument("--history", action="store_true", help="Also index public and database history")
    web = sub.add_parser("serve", help="Serve the site and refresh periodically")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8765)
    web.add_argument("--interval", type=int, default=900, metavar="SECONDS")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.command == "serve":
        if args.interval < 60:
            parser.error("Refresh interval must be at least 60 seconds")
        serve(args)
        return 0
    try:
        success = refresh()
        if args.history:
            success = index_edition() and success
        return 0 if success else 1
    except (OSError, ValueError) as error:
        LOG.error("%s", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
