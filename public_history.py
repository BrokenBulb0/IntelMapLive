"""Maintain the public, bounded history of publisher headlines."""

from bisect import bisect_right
from datetime import date, datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
from urllib.parse import urlsplit

import national


DATA = Path(__file__).resolve().parent / "web" / "data"
WINDOW = timedelta(days=30)
MAX_ITEMS = 2_000
MAX_BYTES = 5_000_000
MAX_REVISIONS = 8
FIELDS = frozenset("""
    id url title published_at time_basis time_precision first_seen_at source_id source_name kind
    country_code region location_label topic topics regions sectors language translated original_language
    original_title translation_model report_type issuer issuer_host collected_at role license author
""".split())
METADATA = {"status", "checked_at", "cadence", "revisions"}
REQUIRED = METADATA | {"id", "title", "url", "published_at", "time_basis", "first_seen_at",
                       "source_id", "source_name", "kind", "country_code", "language", "translated"}
TELEGRAM = re.compile(r"(^|\.)(t\.me|telegram\.(me|org|dog)|telegra\.ph)\.?$", re.I)


def _timestamp(value):
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", value):
        raise ValueError("Expected a UTC timestamp")
    return datetime.fromisoformat(value[:-1] + "+00:00")


def _in_window(item, checked):
    value = item["published_at"]
    if item.get("time_precision") == "day":
        day = date.fromisoformat(value)
        return value == day.isoformat() and (checked - WINDOW).date() < day <= checked.date()
    return checked - WINDOW <= _timestamp(value) <= checked


def _order(item):
    return item["published_at"], item["id"]


def _text(value, length=512):
    return isinstance(value, str) and 0 < len(value) <= length and bool(value.strip())


def _check_source(row, sources):
    from newsroom import public_url
    host = urlsplit(public_url(row["url"])).hostname
    if TELEGRAM.search(host) or row["id"] != hashlib.sha256(row["url"].encode()).hexdigest()[:20]:
        raise ValueError("Invalid headline URL or ID")
    sid = row["source_id"]
    if row["status"] == "curated":
        if row["kind"] != "publisher" or sid != "publisher-" + hashlib.sha256(host.encode()).hexdigest()[:10]:
            raise ValueError("Unexpected editorial publisher")
    else:
        source = sources.get("un-aid" if sid == "un-news" else sid)
        if not source or source.kind != row["kind"] or host not in source.hosts:
            raise ValueError("Unrecognized headline source")
    if sid == national.SOURCE_ID:
        if (row.get("report_type") != "statement" or row.get("time_precision") != "day"
                or row.get("issuer_host") != host or national.HOSTS.get(row["country_code"]) != host):
            raise ValueError("Unexpected statement issuer")
    elif "report_type" in row:
        raise ValueError("Unexpected statement")


def validate(data):
    """Validate both newly built snapshots and untrusted Pages responses."""
    from newsroom import SOURCES
    if (not isinstance(data, dict) or set(data) != {"version", "items", "checked_at", "first_edition_at", "truncated"}
            or type(data["version"]) is not int or data["version"] != 1 or type(data["truncated"]) is not bool
            or not isinstance(data["items"], list) or len(data["items"]) > MAX_ITEMS):
        raise ValueError("Invalid history schema")
    checked = _timestamp(data["checked_at"])
    if _timestamp(data["first_edition_at"]) > checked:
        raise ValueError("Invalid first edition date")
    sources = {source.id: source for source in SOURCES}
    ids, previous = set(), None
    for row in data["items"]:
        if not isinstance(row, dict) or not REQUIRED <= row.keys() <= FIELDS | METADATA:
            raise ValueError("Unexpected history fields")
        for key, value in row.items():
            if key in {"topics", "regions", "sectors"}:
                if not isinstance(value, list) or len(value) > 20 or not all(_text(s, 100) for s in value):
                    raise ValueError("Invalid history labels")
            elif key not in {"revisions", "country_code", "translated"} and not _text(value, 2048 if key == "url" else 512):
                size = len(value) if isinstance(value, str) else type(value).__name__
                identifier = row["id"] if re.fullmatch(r"[a-f0-9]{20}", str(row["id"])) else "unknown"
                raise ValueError(f"Invalid history field {key} ({size}) for record {identifier}")
        if (row["status"] not in {"curated", "ok", "stale"} or row["time_basis"] not in {"published", "source_updated"}
                or row.get("time_precision", "day") != "day" or not _in_window(row, checked)
                or row["country_code"] is not None and (not isinstance(row["country_code"], str)
                                                        or row["country_code"] not in national.COUNTRIES)
                or type(row["translated"]) is not bool
                or row["translated"] != ("original_title" in row) or row["translated"] != ("original_language" in row)
                or row["id"] in ids or previous and _order(row) > previous):
            raise ValueError("Invalid or unsorted history row")
        _check_source(row, sources)
        ids.add(row["id"])
        previous = _order(row)
        observed, first = _timestamp(row["checked_at"]), _timestamp(row["first_seen_at"])
        if (not first <= observed <= checked or "collected_at" in row and _timestamp(row["collected_at"]) > observed
                or not isinstance(row["revisions"], list) or len(row["revisions"]) > MAX_REVISIONS):
            raise ValueError("Invalid history observations")
        title = row.get("original_title", row["title"])
        for revision in row["revisions"]:
            if (not isinstance(revision, dict) or set(revision) != {"title", "observed_at"}
                    or not _text(revision["title"]) or revision["title"] == title
                    or not first <= _timestamp(revision["observed_at"]) < observed):
                raise ValueError("Invalid headline revision")
            observed, title = _timestamp(revision["observed_at"]), revision["title"]


def _headline(item, sources, checked_at, old):
    # UN News may be present in multiple section feeds. The collector prefers
    # a successful edition over one retained after a failed check.
    editions = [sources[key] for key in item.get("edition_ids", [item["source_id"]])]
    source = next((s for s in editions if s["status"] == "ok"), editions[0])
    row = {k: v for k, v in item.items() if k in FIELDS and v != ""}
    # An older edition may have cached an oversized machine translation.
    # Its original title and language still carry the publication record.
    if row.get("translated") and not _text(row.get("title")) and _text(row.get("original_title")):
        row["title"] = row.pop("original_title")
        row["language"] = row.pop("original_language")
        row.pop("translation_model", None)
        row["translated"] = False
    status = "stale" if item.get("cached") else source["status"]
    cadence = "Editorial review" if status == "curated" else "Each scheduled refresh"
    row.update(status=status, checked_at=source.get("checked_at", checked_at),
               cadence=source.get("cadence", cadence), revisions=[])
    if old:
        row["first_seen_at"] = min(old["first_seen_at"], row["first_seen_at"])
        row["revisions"] = old["revisions"][:]
        before = old.get("original_title", old["title"])
        if before != row.get("original_title", row["title"]) and old["checked_at"] < row["checked_at"]:
            row["revisions"].insert(0, {"title": before, "observed_at": old["checked_at"]})
            del row["revisions"][MAX_REVISIONS:]
    return row


def build(feed, previous=None):
    """Merge one edition. Facing an older feed, retain the newer known history."""
    checked = _timestamp(feed["checked_at"])
    previous = previous or {}
    if previous and _timestamp(previous["checked_at"]) > checked:
        return previous
    sources = {source["id"]: source for source in feed["sources"]}
    rows = {r["id"]: r for r in previous.get("items", []) if _in_window(r, checked)}
    for lead in feed["items"]:
        for item in [lead, *lead.get("coverage", [])]:
            if (item.get("archive") or item["kind"] == "telegram"
                    or TELEGRAM.search(urlsplit(item["url"]).hostname or "") or not _in_window(item, checked)):
                continue
            uid = item["id"]
            rows[uid] = _headline(item, sources, feed["checked_at"], rows.get(uid))
    ordered = sorted(rows.values(), key=_order, reverse=True)
    data = {"version": 1, "checked_at": feed["checked_at"],
            "first_edition_at": previous.get("first_edition_at", feed["checked_at"]),
            "truncated": len(ordered) > MAX_ITEMS or bool(previous.get("truncated") and
                         previous["items"] and previous["items"][-1]["id"] in rows),
            "items": ordered[:MAX_ITEMS]}

    # Match newsroom.write_snapshot's pretty-printed UTF-8 representation.
    def size(count):
        return len(json.dumps({**data, "items": data["items"][:count]}, ensure_ascii=False, indent=2).encode()) + 1

    if size(len(data["items"])) > MAX_BYTES:
        data["truncated"] = True
        count = bisect_right(range(len(data["items"]) + 1), MAX_BYTES, key=size) - 1
        del data["items"][count:]
    validate(data)
    return data


def _read(path, limit):
    with path.open("rb") as f:
        raw = f.read(limit + 1)
    if len(raw) > limit:
        raise ValueError(f"{path.name} exceeds size limit")
    return json.loads(raw)


def _update(directory):
    from newsroom import write_snapshot
    path = directory / "history.json"
    previous = _read(path, MAX_BYTES) if path.exists() else None
    if previous is not None:
        validate(previous)
    feed = _read(directory / "feed.json", 4_000_000)
    if feed.get("version") != 1 or not isinstance(feed.get("items"), list) or not feed.get("sources"):
        raise ValueError("Unexpected feed schema")
    result = build(feed, previous)
    if result != previous:
        write_snapshot(path, result)
    return result


def update(directory):
    """Serialize concurrent CLI and worker imports with the shared newsroom lock."""
    from newsroom import ROOT, writer_lock
    with writer_lock(ROOT):
        return _update(directory)


if __name__ == "__main__":
    history = update(DATA)
    print(f"History contains {len(history['items'])} headlines through {history['checked_at']}")
