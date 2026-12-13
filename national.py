"""Dated government headlines via the UN DPPA/QCRI Diplomatic Pulse public search."""

from datetime import date, datetime
import json
from pathlib import Path
import re
from urllib.parse import urlencode, urlsplit

ROOT = Path(__file__).resolve().parent
COUNTRIES = json.loads((ROOT / "web/data/countries.json").read_text(encoding="utf-8"))
HOSTS = json.loads((ROOT / "editorial/statement-hosts.json").read_text(encoding="utf-8"))
CODES = {country["issuer"]: code for code, country in COUNTRIES.items()}
CODES.update({"Türkiye": "TR", "Bolivia": "BO", "Moldova": "MD"})
LANGUAGES = {"English": "en", "French": "fr", "Arabic": "ar", "Spanish": "es", "Portuguese": "pt",
             "Catalan": "ca", "Macedonian": "mk", "Central Khmer": "km", "Hungarian": "hu",
             "Italian": "it", "Amharic": "am", "Swahili": "sw", "Korean": "ko", "Russian": "ru",
             "Chinese": "zh", "German": "de", "Japanese": "ja", "Dutch": "nl", "Turkish": "tr"}
INDEX = "https://dpes-staging.tanbih.org/statements/_search"
ABOUT = "https://diplomaticpulse.org/en/about/"
SOURCE_ID = "diplomatic-pulse"
ARCHIVE_ID = "un-debate-81"
ARCHIVE_HOSTS = {"DM": "webtv.un.org", "LT": "estatements.un.org", "MY": "www.kln.gov.my", "SR": "gov.sr"}


def addresses(path, checked):
    """Reviewed publication facts only. These records have no automated update cycle."""
    records = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(records, dict) or len(records) > len(COUNTRIES):
        raise ValueError("Unexpected national address collection")
    seen = set()
    for code, row in records.items():
        host = ARCHIVE_HOSTS.get(code, "www.youtube.com")
        url = urlsplit(row["url"])
        if (code not in COUNTRIES or code in HOSTS or row["session"] != 81
                or url.scheme != "https" or url.netloc != host or not url.path
                or (host == "www.youtube.com" and not re.fullmatch(r"https://www\.youtube\.com/watch\?v=[\w-]{11}", row["url"]))
                or row["url"] in seen
                or not all(isinstance(row[k], str) and 0 < len(row[k].strip()) <= 130 for k in ("speaker","role"))):
            raise ValueError(f"Invalid national address for {code}")
        seen.add(row["url"])
        day = date.fromisoformat(row["published_at"])
        if day.year != 2026 or day.month != 9 or day.isoformat() > checked[:10]:
            raise ValueError("Invalid address publication date")
        yield code, row


def query_url(checked):
    # One bounded request, one result per issuing government. Never fetch speech text.
    query = {"size": 250, "_source": ["country", "title", "url", "posted_date", "language"],
             "query": {"range": {"posted_date": {"gte": "2019-01-01", "lte": checked[:10]}}},
             "sort": [{"posted_date": {"order": "desc"}}], "collapse": {"field": "country.keyword"}}
    return INDEX + "?" + urlencode({"source_content_type": "application/json",
                                    "source": json.dumps(query, separators=(",", ":"))})


def read(raw, checked, public_url):
    try:
        data = json.loads(raw)
        hits = data["hits"]["hits"]
        if (data["timed_out"] is not False or data["_shards"]["failed"] or
                not isinstance(hits, list) or len(hits) > 250):
            raise ValueError("Partial statement index")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Invalid statement index") from error
    rows = {}
    for hit in hits:
        try:
            item = hit["_source"]
            code = CODES.get(item["country"])
            if code not in HOSTS:
                continue
            url = public_url(item["url"])
            if urlsplit(url).hostname != HOSTS[code]:
                continue
            # The index mixes timestamps with and without offsets, including midnight
            # placeholders. Preserve the issuer's calendar day without inventing UTC.
            day = datetime.fromisoformat(item["posted_date"].replace("Z", "+00:00")).date().isoformat()
            title = " ".join(item["title"].split())
            if (day > checked[:10] or day < "2019-01-01" or not title or len(title) > 500
                    or re.search(r"https?://|www\.|t\.me/|<[^>]+>", title, re.I)):
                continue
            language = LANGUAGES.get(item["language"].split(";")[0], "und")
            if code not in rows or rows[code][0] < day:
                rows[code] = (day, title, url, language)
        except (ValueError, AttributeError, TypeError, KeyError, OverflowError):
            continue
    if not rows:
        raise ValueError("No valid national statements")
    return rows


def preserve_missing(rows, prior):
    """A partial result or an issuer changing domain must not erase its last record."""
    current = {item["country_code"]: item for item in rows}
    for old in prior:
        if old.get("source_id") != SOURCE_ID or old.get("country_code") not in HOSTS:
            continue
        code = old["country_code"]
        if code not in current or current[code]["published_at"] < old["published_at"]:
            current[code] = dict(old, cached=True)
    return list(current.values())
