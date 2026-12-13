"""Refresh a source-backed, monthly snapshot of geocoded UCDP conflict events."""

import csv
from datetime import date, datetime, timedelta, timezone
import io
import json
import logging
import math
import re
import subprocess
from urllib.parse import urljoin, urlsplit
import xml.etree.ElementTree as ET

CATALOGUE_URL = "https://ucdp.uu.se/downloads/"
SOURCE_URL = "https://ucdp.uu.se/downloads/"
MAX_CSV_BYTES = 24_000_000
MAX_EVENTS = 100_000
WINDOW_DAYS = 180
LOG = logging.getLogger("conflicts")
RELEASE_LINK = re.compile(r"(?:https://ucdp\.uu\.se)?(/downloads/candidateged/GEDEvent_v([0-9_]+)\.csv)")
REQUIRED_COLUMNS = {"id", "type_of_violence", "conflict_name", "side_a", "side_b", "latitude",
                    "longitude", "country", "region", "date_start", "date_end", "date_prec", "where_prec",
                    "best", "low", "high"}
VIOLENCE_TYPES = {"1": "State-based conflict", "2": "Non-state conflict", "3": "One-sided violence"}


def _download(download, url, max_bytes=None):
    if max_bytes is None:
        return download(url)
    try:
        return download(url, max_bytes=max_bytes)
    except TypeError as error:
        # Existing offline callers often inject a one-argument downloader.
        if "max_bytes" not in str(error):
            raise
        return download(url)


def _monthly_version(version):
    match = re.fullmatch(r"([0-9]{2})\.0\.(0?[1-9]|1[0-2])", version or "")
    return tuple(map(int, match.groups())) if match else None


def _release(download, previous_version):
    page = _download(download, CATALOGUE_URL)
    if isinstance(page, bytes):
        page = page.decode("utf-8", errors="replace")
    candidates = []
    for path, version in RELEASE_LINK.findall(page):
        version = version.replace("_", ".")
        parts = _monthly_version(version)
        if parts:
            candidates.append((parts, version, urljoin(CATALOGUE_URL, path)))
    if not candidates:
        raise ValueError("UCDP monthly candidate release link was not found")
    parts, version, url = max(candidates)
    prior = _monthly_version(previous_version)
    if prior and parts < prior:
        raise ValueError("UCDP returned an older release")
    host = urlsplit(url)
    if host.scheme != "https" or host.hostname != "ucdp.uu.se":
        raise ValueError("Unexpected UCDP release host")
    return version, url


def _number(value, *, integer=False, minimum=0, maximum=math.inf):
    if value is None or not str(value).strip():
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number) or not minimum <= number <= maximum or (integer and not number.is_integer()):
        return None
    return int(number) if integer else number


def _date(value):
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10]).isoformat()
    except (TypeError, ValueError):
        return None


def _references(value):
    text = (value or "").strip()
    if not text:
        return []
    if "///" in text:
        parts = text.split("///")
    elif re.search(r'"\s*;\s*"', text):
        parts = re.split(r'"\s*;\s*"', text)
    else:
        parts = [text]
    references = []
    remaining = 4000
    for part in parts:
        reference = part.strip().strip('"').strip()
        if not reference or remaining <= 0 or len(references) >= 8:
            continue
        reference = reference[:min(800, remaining)]
        references.append(reference)
        remaining -= len(reference)
    return references


def _event(row, checked_day, floor):
    start, end = _date(row.get("date_start")), _date(row.get("date_end"))
    if not start or not end or start > end or end < floor or end > checked_day:
        return None
    lat = _number(row.get("latitude"), minimum=-90, maximum=90)
    lon = _number(row.get("longitude"), minimum=-180, maximum=180)
    if lat is None or lon is None:
        return None
    identifier = (row.get("id") or "").strip()
    if not identifier.isdigit():
        return None
    violence = (row.get("type_of_violence") or "").strip()
    if violence not in VIOLENCE_TYPES:
        return None
    return {
        "id": identifier,
        "date_start": start,
        "date_end": end,
        "date_precision": _number(row.get("date_prec"), integer=True),
        "location_precision": _number(row.get("where_prec"), integer=True),
        "type_of_violence": int(violence),
        "type_label": VIOLENCE_TYPES[violence],
        "conflict_name": (row.get("conflict_name") or "Organized violence event").strip()[:300],
        "side_a": (row.get("side_a") or "").strip()[:200],
        "side_b": (row.get("side_b") or "").strip()[:200],
        "where_description": (row.get("where_description") or row.get("where_coordinates") or "").strip()[:300],
        "admin1": (row.get("adm_1") or "").strip()[:160],
        "country": (row.get("country") or "").strip()[:120],
        "region": (row.get("region") or "").strip()[:80],
        "latitude": lat,
        "longitude": lon,
        "fatalities_best": _number(row.get("best"), integer=True),
        "fatalities_low": _number(row.get("low"), integer=True),
        "fatalities_high": _number(row.get("high"), integer=True),
        "source_count": _number(row.get("number_of_sources"), integer=True),
        "source_references": _references(row.get("source_article")),
        "source_original": (row.get("source_original") or "").strip()[:320],
        "code_status": (row.get("code_status") or "").strip()[:40],
        "event_clarity": _number(row.get("event_clarity"), integer=True),
    }


def conflict_snapshot(previous, checked_at, download):
    """Load the newest official monthly CSV and retain a recent, mapped event window."""
    try:
        version, release_url = _release(download, previous.get("release_version"))
        raw = _download(download, release_url, MAX_CSV_BYTES)
        if not isinstance(raw, (bytes, bytearray)):
            raise ValueError("UCDP returned an invalid CSV body")
        if len(raw) > MAX_CSV_BYTES:
            raise ValueError("UCDP candidate release exceeds the size limit")
        text = bytes(raw).decode("utf-8-sig")
        reader = csv.DictReader(io.StringIO(text, newline=""))
        if not reader.fieldnames or not REQUIRED_COLUMNS.issubset(reader.fieldnames):
            raise ValueError("UCDP candidate release has an unexpected schema")
        checked_day = date.fromisoformat(checked_at[:10])
        checked_day_text = checked_day.isoformat()
        floor = (checked_day - timedelta(days=WINDOW_DAYS)).isoformat()
        items = []
        identifiers = set()
        for row_count, row in enumerate(reader, start=1):
            if row_count > MAX_EVENTS:
                raise ValueError("UCDP candidate release has too many rows")
            identifier = (row["id"] or "").strip()
            if identifier.isdigit():
                numeric_id = int(identifier)
                if numeric_id in identifiers:
                    raise ValueError("UCDP candidate release has duplicate event IDs")
                identifiers.add(numeric_id)
            event = _event(row, checked_day_text, floor)
            if event:
                items.append(event)
        if not items:
            raise ValueError("UCDP candidate release has no usable events in the mapped window")
        items.sort(key=lambda event: (event["date_end"], int(event["id"])), reverse=True)
        coverage_from = items[-1]["date_end"]
        coverage_to = items[0]["date_end"]
        status, source_updated = "ok", checked_at
        if version == previous.get("release_version") and items == previous.get("items"):
            source_updated = previous.get("updated_at") or checked_at
    except (OSError, ValueError, TypeError, UnicodeError, csv.Error, ET.ParseError,
            subprocess.SubprocessError) as error:
        LOG.warning("UCDP candidate refresh failed: %s", error)
        items = previous.get("items", [])
        version = previous.get("release_version")
        release_url = previous.get("release_url") or SOURCE_URL
        coverage_from = previous.get("coverage_from")
        coverage_to = previous.get("coverage_to")
        source_updated = previous.get("updated_at")
        status = "stale" if items else "unavailable"

    return {
        "version": 1,
        "source_id": "ucdp-candidate",
        "source_name": "UCDP Candidate Events",
        "source_url": SOURCE_URL,
        "license": "CC BY 4.0",
        "attribution": "Uppsala Conflict Data Program (UCDP)",
        "release_url": release_url,
        "release_version": version,
        "cadence": "monthly",
        "status": status,
        "checked_at": checked_at,
        "updated_at": source_updated,
        "window_days": WINDOW_DAYS,
        "coverage_from": coverage_from,
        "coverage_to": coverage_to,
        "items": items,
    }
