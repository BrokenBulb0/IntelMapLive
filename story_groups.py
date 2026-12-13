"""Conservative syndication grouping for the news wire, after editorial links."""

import re
import unicodedata
from datetime import datetime, timedelta


WINDOW = timedelta(hours=24)
PREFIX = re.compile(r"^(?:breaking(?: news)?|update|última hora|actualización)\s*[:|–—]\s*")
# Retain signs, units and separators inside figures. Word order, dates, names
# and negation all matter, even when two headlines share nearly every word.
PUNCTUATION = re.compile(r'''["“”«»!?¡¿…]|(?<!\d)[.,:;]|[.,:;](?!\d)|\s[–—|]\s''')


def _headline_key(item):
    if (item.get("kind") not in ("publisher", "official")
            or item.get("archive") or item.get("report_type") or item.get("primary_url")
            or item.get("time_basis") == "statement_date" or item.get("time_precision") == "day"):
        return None
    location = item.get("country_code")
    if not location:
        location = (item.get("region"), item.get("location_label"))
        if not all(location):
            return None
    prefix = "original_" if item.get("translated") else ""
    language, title = item.get(prefix + "language"), item.get(prefix + "title")
    if not language or not title:
        return None
    title = PREFIX.sub("", unicodedata.normalize("NFC", title).strip().casefold())
    words = tuple(PUNCTUATION.sub(" ", title).split())
    if len({word for word in words if any(c.isalpha() for c in word)}) < 5:
        return None
    return item["kind"], location, language, words


def _flatten(item):
    yield {k: v for k, v in item.items() if k not in ("coverage", "coverage_updated_at", "group_method")}
    for child in item.get("coverage", []):
        yield from _flatten(child)


def _source_order(item):
    # The collector stores UTC ISO strings, or calendar dates for statements.
    return item["published_at"], item["id"]


def group_reports(items):
    """Return flat, newest-first coverage lists without changing source rows.

    Editorial groups retain their primary article. Automatic matches require
    the same original headline after presentation-only normalization and
    must all fall within one window anchored to the newest source timestamp.
    """
    stories = []
    candidates = []
    for item in items:
        if item.get("coverage"):
            lead, *children = _flatten(item)
            lead["coverage"] = sorted(children, key=_source_order, reverse=True)
            lead["coverage_updated_at"] = max(lead["published_at"], lead["coverage"][0]["published_at"])
            if item.get("group_method"):
                lead["group_method"] = item["group_method"]
            stories.append(lead)
            continue
        key = _headline_key(item)
        if key is not None and isinstance(item.get("published_at"), str):
            try:
                stamp = datetime.fromisoformat(item["published_at"].replace("Z", "+00:00"))
            except ValueError:
                stamp = None
            if stamp and stamp.tzinfo:
                candidates.append((stamp, item["id"], key, item))
                continue
        stories.append(item)

    latest = {}
    candidates.sort(key=lambda row: row[:2], reverse=True)
    for stamp, _, key, item in candidates:
        if key not in latest or latest[key][0] - stamp >= WINDOW:
            lead = dict(item)
            latest[key] = stamp, lead
            stories.append(lead)
        else:
            _, lead = latest[key]
            lead.setdefault("coverage", []).append(item)
            lead["coverage_updated_at"] = lead["published_at"]
            lead["group_method"] = "headline_similarity"
    return stories
