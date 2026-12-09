"""Validate the data snapshots that the static GitHub Pages site will publish."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "web" / "data"


def load_snapshot(name):
    path = DATA / name
    with path.open(encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict):
        raise ValueError(f"{name} must contain a JSON object")
    return payload


def main():
    feed = load_snapshot("feed.json")
    if not isinstance(feed.get("items"), list) or not isinstance(feed.get("sources"), list):
        raise ValueError("feed.json must contain item and source lists")

    earthquakes = load_snapshot("earthquakes.json")
    if earthquakes.get("status") not in {"ok", "stale", "unavailable"} or not isinstance(earthquakes.get("items"), list):
        raise ValueError("earthquakes.json has an invalid status or item list")

    conflicts = load_snapshot("conflicts.json")
    if conflicts.get("source_id") != "ucdp-candidate":
        raise ValueError("conflicts.json is missing UCDP source metadata")
    if conflicts.get("status") not in {"ok", "stale", "unavailable"} or not isinstance(conflicts.get("items"), list):
        raise ValueError("conflicts.json has an invalid status or item list")
    if conflicts.get("status") != "unavailable" and not conflicts.get("release_version"):
        raise ValueError("available UCDP snapshots must include a release version")

    print(
        "Validated static snapshots: "
        f"{len(feed['items'])} reports, "
        f"{len(earthquakes['items'])} earthquakes ({earthquakes['status']}), "
        f"{len(conflicts['items'])} conflict events ({conflicts['status']})"
    )


if __name__ == "__main__":
    main()
