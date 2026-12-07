"""Read the USGS seven-day magnitude 4.5+ catalogue for the public globe."""

from datetime import datetime, timedelta, timezone
import json
import logging
import math
import re
import subprocess
from urllib.parse import urlsplit

USGS_FEED = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/4.5_week.geojson"
LOG = logging.getLogger("earthquakes")


def number(value):
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def iso_time(milliseconds):
    stamp = datetime.fromtimestamp(number(milliseconds) / 1000, timezone.utc)
    return stamp.isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_event(feature):
    props = feature["properties"]
    if props.get("type") != "earthquake":
        return None
    identifier = feature["id"]
    if not isinstance(identifier, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+", identifier):
        raise ValueError("Invalid USGS event ID")
    geometry = feature["geometry"]
    if geometry["type"] != "Point":
        raise ValueError("Expected an epicenter")
    lon, lat, depth = map(number, geometry["coordinates"])
    mag = number(props["mag"])
    if not (-180 <= lon <= 180 and -90 <= lat <= 90):
        raise ValueError("Invalid epicenter coordinates")
    if mag < 4.5:
        return None
    url = urlsplit(props["url"])
    if (url.scheme, url.netloc, url.path.rstrip("/")) != (
            "https", "earthquake.usgs.gov", "/earthquakes/eventpage/" + identifier):
        raise ValueError("Unexpected event URL")
    place = props.get("place") or "Location unspecified"
    return {"id": identifier, "title": f"M {mag:.1f} · {place}", "place": place,
            "magnitude": mag, "depth_km": depth, "latitude": lat, "longitude": lon,
            "occurred_at": iso_time(props["time"]), "updated_at": iso_time(props["updated"]),
            "url": f"https://earthquake.usgs.gov/earthquakes/eventpage/{identifier}"}


def earthquake_snapshot(previous, checked_at, download):
    try:
        data = json.loads(download(USGS_FEED))
        features = data["features"]
        if (data["type"] != "FeatureCollection" or not isinstance(features, list)
                or data["metadata"]["status"] != 200 or data["metadata"]["count"] != len(features)):
            raise ValueError("Incomplete USGS catalogue")
        updated = iso_time(data["metadata"]["generated"])
        if previous.get("updated_at") and previous["updated_at"] > updated:
            raise ValueError("USGS returned an older catalogue")
        events = {}
        for feature in features:
            event = parse_event(feature)
            if event and (event["id"] not in events or event["updated_at"] > events[event["id"]]["updated_at"]):
                events[event["id"]] = event
        items = sorted(events.values(), key=lambda event: (event["occurred_at"], event["id"]), reverse=True)
        age = datetime.fromisoformat(checked_at.replace("Z", "+00:00")) - datetime.fromisoformat(updated.replace("Z", "+00:00"))
        if age < -timedelta(minutes=5):
            raise ValueError("USGS catalogue timestamp is in the future")
        status = "stale" if age > timedelta(hours=1) else "ok"
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, subprocess.SubprocessError) as error:
        LOG.warning("USGS update failed: %s", error)
        updated = previous.get("updated_at")
        items = previous.get("items", [])
        status = "stale" if updated else "unavailable"
    return {"version": 1, "source": "USGS", "source_url": USGS_FEED,
            "status": status, "checked_at": checked_at, "updated_at": updated, "items": items}
