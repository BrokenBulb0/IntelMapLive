"""Validate public snapshots and optionally seed a new Pages build from the last edition."""

import argparse
from datetime import date, datetime, timedelta, timezone
from http.client import HTTPException
import json
import math
from pathlib import Path
import re
import sys
from urllib.parse import urlsplit
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from conflicts import _monthly_version, SOURCE_URL
from earthquakes import USGS_FEED
from newsroom import public_url, SOURCES, write_snapshot
import national
import public_history

DATA = ROOT / "web" / "data"
PUBLISHED = "https://brokenbulb0.github.io/IntelMapLive/data/"
LIMITS = {"feed.json": 4_000_000, "history.json": public_history.MAX_BYTES,
          "earthquakes.json": 2_000_000, "conflicts.json": 24_000_000}
STATUSES = {"ok", "stale", "unavailable"}
HOSTS = {source.id: source.hosts for source in SOURCES}
HOSTS["un-news"] = HOSTS["un-aid"]


def timestamp(value):
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("A timestamp requires a timezone")
    return stamp


def coordinates(item, optional=False):
    if optional and item.get("latitude") is None and item.get("longitude") is None:
        return
    for key, limit in (("latitude", 90), ("longitude", 180)):
        value = item[key]
        if type(value) not in (float, int) or not -limit <= value <= limit:
            raise ValueError(f"Invalid {key}")


def publisher_host(row):
    host = urlsplit(public_url(row["url"])).hostname
    if row["kind"] not in {"publisher", "official"} or re.search(r"(^|\.)(t\.me|telegram\.(me|org|dog)|telegra\.ph)$", host):
        raise ValueError("Unexpected public reporting source")
    return host


def validate_feed(data):
    if not isinstance(data["sources"], list) or not data["sources"]:
        raise ValueError("Feed requires source metadata")
    curated = {}
    for source in data["sources"]:
        host = publisher_host(source)
        if source["status"] == "curated":
            curated[source["id"]] = (host,)
        elif source["status"] in STATUSES:
            timestamp(source["checked_at"])
            if source.get("updated_at"):
                timestamp(source["updated_at"])
        else:
            raise ValueError("Invalid feed source status")
    for lead in data["items"]:
        for item in [lead, *lead.get("coverage", [])]:
            if not item["id"] or not item["title"].strip() or not isinstance(item["summary"], str):
                raise ValueError("Invalid report")
            source = item["source_id"]
            if publisher_host(item) not in HOSTS.get(source, curated.get(source, ())):
                raise ValueError(f"Unexpected publisher host for {source}")
            if source == national.SOURCE_ID and publisher_host(item) != national.HOSTS.get(item["country_code"]):
                raise ValueError("Unexpected issuing country for statement")
            coordinates(item, optional=True)
            timestamp(item["first_seen_at"])
            published = item["published_at"]
            if len(published) == 10:
                date.fromisoformat(published)
            else:
                timestamp(published)


def validate_events(name, data):
    if data["status"] not in STATUSES:
        raise ValueError("Invalid event status")
    available = data["status"] != "unavailable"
    if available:
        timestamp(data["updated_at"])
    elif data["items"]:
        raise ValueError("Unavailable catalogue contains events")
    conflict = name == "conflicts.json"
    if conflict:
        if data["source_id"] != "ucdp-candidate" or data["source_url"] != SOURCE_URL:
            raise ValueError("Unexpected UCDP source")
        if available:
            version = data["release_version"]
            if not _monthly_version(version) or not data["items"]:
                raise ValueError("Invalid or empty UCDP release")
            if data["release_url"] != SOURCE_URL + "candidateged/GEDEvent_v" + version.replace(".", "_") + ".csv":
                raise ValueError("Unexpected UCDP release URL")
    elif data["source"] != "USGS" or data["source_url"] != USGS_FEED:
        raise ValueError("Unexpected USGS source")
    seen = set()
    for item in data["items"]:
        identifier = item["id"]
        if not isinstance(identifier, str) or not identifier or identifier in seen:
            raise ValueError("Missing or duplicate event ID")
        seen.add(identifier)
        coordinates(item)
        if conflict:
            if not identifier.isdigit() or date.fromisoformat(item["date_start"]) > date.fromisoformat(item["date_end"]):
                raise ValueError("Invalid UCDP event ID or date range")
        else:
            timestamp(item["occurred_at"])
            timestamp(item["updated_at"])
            if (not re.fullmatch(r"[a-zA-Z0-9_-]+", identifier)
                    or item["url"] != "https://earthquake.usgs.gov/earthquakes/eventpage/" + identifier
                    or not math.isfinite(item["magnitude"]) or not math.isfinite(item["depth_km"])):
                raise ValueError("Invalid USGS record")


def decode(name, raw):
    if len(raw) > LIMITS[name]:
        raise ValueError(f"{name} exceeds size limit")
    data = json.loads(raw)
    if name == "history.json":
        public_history.validate(data)
        return data
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("items"), list):
        raise ValueError(f"Invalid {name} schema")
    timestamp(data["checked_at"])
    if name == "feed.json":
        validate_feed(data)
    else:
        validate_events(name, data)
    return data


def published_snapshot(name):
    url = PUBLISHED + name
    with urlopen(url, timeout=15) as response:
        if response.geturl() != url or response.status != 200:
            raise ValueError("Unexpected Pages response")
        return decode(name, response.read(LIMITS[name] + 1))


def should_restore(name, local, remote):
    checked = timestamp(remote["checked_at"])
    if checked <= timestamp(local["checked_at"]) or checked > datetime.now(timezone.utc) + timedelta(minutes=5):
        return False
    if not remote["items"] or remote.get("status") == "unavailable":
        return False
    if name == "history.json":
        # A fresh deployment without its predecessor is an incomplete history.
        return timestamp(remote["first_edition_at"]) <= timestamp(local["first_edition_at"])
    if name == "conflicts.json" and local.get("release_version"):
        old = _monthly_version(local["release_version"])
        new = _monthly_version(remote["release_version"])
        # Older builds dropped points with signed coordinates. A later check of
        # that same CSV must never overwrite the more complete bundled version.
        if new < old or (new == old and len(remote["items"]) < len(local["items"])):
            return False
    if local.get("updated_at"):
        return bool(remote.get("updated_at")) and timestamp(remote["updated_at"]) >= timestamp(local["updated_at"])
    return True


def restore(name, local, directory):
    try:
        remote = published_snapshot(name)
        if not should_restore(name, local, remote):
            return local
        write_snapshot(directory / name, remote)
    except (OSError, HTTPException, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError) as error:
        print(f"::warning::Keeping bundled {name}. Pages restore failed ({type(error).__name__}).")
        return local
    print(f"Restored {name} checked at {remote['checked_at']}")
    return remote


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true", help="Use newer, validated Pages snapshots before refreshing")
    args = parser.parse_args()
    for name in LIMITS:
        data = decode(name, (DATA / name).read_bytes())
        if args.restore:
            data = restore(name, data, DATA)
        print(f"Validated {name}: {len(data['items'])} items, checked {data['checked_at']}")


if __name__ == "__main__":
    main()
