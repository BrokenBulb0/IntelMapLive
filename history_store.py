"""Version validated snapshots in a private SQLite or PostgreSQL archive."""

import argparse
from contextlib import contextmanager
from datetime import date, datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3


ROOT = Path(__file__).resolve().parent
DEFAULT_DB = ROOT / ".intelmap" / "history.sqlite3"
LAYERS = {"feed": ("report", "statement"), "conflicts": ("conflict",), "earthquakes": ("earthquake",)}
DATE_KEYS = {"report": "published_at", "statement": "published_at", "conflict": "date_end", "earthquake": "occurred_at"}
SEARCH_FIELDS = ("title", "original_title", "summary", "issuer", "location_label", "topic", "place",
                 "country", "admin1", "where_description", "conflict_name", "type_label", "side_a", "side_b")

# ISO dates keep day-level precision. All sortable timestamps use the same UTC offset.
SCHEMA = (
    """CREATE TABLE IF NOT EXISTS intelmap_checks (
        layer TEXT NOT NULL, checked_at TEXT NOT NULL, source_id TEXT NOT NULL, metadata TEXT NOT NULL,
        PRIMARY KEY (layer, checked_at, source_id))""",
    """CREATE TABLE IF NOT EXISTS intelmap_revisions (
        kind TEXT NOT NULL, item_id TEXT NOT NULL, revision_at TEXT NOT NULL,
        first_seen_at TEXT NOT NULL, last_seen_at TEXT NOT NULL, layer TEXT NOT NULL, source_id TEXT NOT NULL,
        date_key TEXT NOT NULL, country TEXT, terms TEXT NOT NULL, fingerprint TEXT NOT NULL,
        body TEXT NOT NULL, is_latest INTEGER NOT NULL,
        PRIMARY KEY (kind, item_id, revision_at),
        FOREIGN KEY (layer, last_seen_at, source_id) REFERENCES intelmap_checks(layer, checked_at, source_id))""",
    """CREATE UNIQUE INDEX IF NOT EXISTS intelmap_latest ON intelmap_revisions(item_id, kind)
        WHERE is_latest = 1""",
    """CREATE INDEX IF NOT EXISTS intelmap_dates ON intelmap_revisions(date_key DESC, kind, item_id)
        WHERE is_latest = 1""",
    """CREATE INDEX IF NOT EXISTS intelmap_publishers ON intelmap_revisions(country, date_key DESC, kind, item_id)
        WHERE is_latest = 1 AND country IS NOT NULL""",
)


class _Session:
    def __init__(self, connection, postgres):
        self.cursor = connection.cursor()
        self.postgres = postgres

    def execute(self, sql, params=(), *, many=False):
        if self.postgres:
            sql = sql.replace("?", "%s")
        if many:
            if params:
                self.cursor.executemany(sql, params)
        else:
            self.cursor.execute(sql, params)
        return self.cursor


@contextmanager
def _connect(database, *, write=False):
    url = os.getenv("INTELMAP_DATABASE_URL") if database is None else None
    if url:
        if not url.startswith(("postgres://", "postgresql://")):
            raise ValueError("INTELMAP_DATABASE_URL must be a PostgreSQL URL")
        try:
            import psycopg
        except ImportError:
            raise RuntimeError("PostgreSQL history requires psycopg 3") from None
        try:
            with psycopg.connect(url, connect_timeout=10) as connection:
                db = _Session(connection, True)
                if write:
                    db.execute("SELECT pg_advisory_xact_lock(20261213)")
                yield db
        except psycopg.Error:
            raise RuntimeError("PostgreSQL history unavailable") from None
    else:
        path = Path(database if database is not None else DEFAULT_DB).resolve()
        if path.is_relative_to((ROOT / "web").resolve()):
            raise ValueError("History must be outside the public directory")
        if not write and not path.exists():
            yield None
            return
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=10)
        try:
            with connection:
                db = _Session(connection, False)
                db.execute("PRAGMA foreign_keys = ON")
                if write:
                    db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            connection.close()


def _iso(value):
    if not isinstance(value, str):
        raise ValueError("Expected an ISO date or timestamp")
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return date.fromisoformat(value).isoformat()
    stamp = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if stamp.tzinfo is None:
        raise ValueError("Expected a timezone")
    return stamp.astimezone(timezone.utc).isoformat()


def _json(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, ensure_ascii=False, separators=(",", ":"))


def _entries(layer, items, sources):
    for lead in items:
        if layer != "feed":
            yield LAYERS[layer][0], lead, ""
            continue
        for row in (lead, *lead.get("coverage", [])):
            item = {k: v for k, v in row.items() if k not in ("coverage", "coverage_updated_at")}
            item["group_id"] = lead["id"]
            kind = "statement" if item.get("report_type") == "statement" else "report"
            source_id = item["source_id"]
            if source_id == "un-news":
                # A UN article may belong to multiple editions. Prefer one that refreshed.
                source_id = max(item["edition_ids"], key=lambda key: sources[key]["status"] == "ok")
            if source_id not in sources:
                raise ValueError("Missing report source metadata")
            yield kind, item, source_id


def _ingest_layer(db, layer, snapshot, counts):
    checked = _iso(snapshot["checked_at"])
    latest, = db.execute("SELECT MAX(checked_at) FROM intelmap_checks WHERE layer = ?", (layer,)).fetchone()
    if latest and checked <= latest:
        return

    items = snapshot.pop("items")
    sources = {row["id"]: row for row in snapshot.pop("sources", [])}
    db.execute("INSERT INTO intelmap_checks VALUES (?, ?, ?, ?)",
               [(layer, checked, key, _json(row)) for key, row in [("", snapshot), *sources.items()]], many=True)
    entries = {}
    for kind, item, source_id in _entries(layer, items, sources):
        key = (kind, item["id"])
        if not isinstance(key[1], str) or not 1 <= len(key[1]) <= 256 or key in entries:
            raise ValueError("Invalid or duplicate history ID")
        entries[key] = item, source_id

    # Limit reads to this snapshot, even after years of rolling catalogues.
    prior = {}
    ids = [identifier for kind, identifier in entries]
    for start in range(0, len(ids), 400):
        batch = ids[start:start + 400]
        slots = ",".join("?" for _ in batch)
        rows = db.execute(f"""SELECT kind, item_id, fingerprint, first_seen_at FROM intelmap_revisions
                              WHERE layer = ? AND is_latest = 1 AND item_id IN ({slots})""", (layer, *batch))
        prior.update({(kind, identifier): (digest, first) for kind, identifier, digest, first in rows})

    keep, observed, retire, create = [], [], [], []
    for (kind, identifier), (item, source_id) in entries.items():
        # Changes to collection state or group membership do not revise a story.
        volatile = ("first_seen_at", "collected_at", "cached", "group_id", "group_method")
        content = {k: v for k, v in item.items() if k not in volatile}
        digest = hashlib.sha256(_json(content).encode()).hexdigest()
        first_seen = _iso(item.get("first_seen_at", checked))
        previous, first = prior.get((kind, identifier), (None, first_seen))
        if previous == digest:
            if layer == "feed":
                keep.append((checked, source_id, _json(item), kind, identifier))
            else:
                observed.append((checked, kind, identifier))
            continue
        if previous:
            retire.append((kind, identifier))
        country = item.get("country_code") if layer == "feed" else None
        if country is not None and not re.fullmatch("[A-Z]{2}", country):
            raise ValueError("Invalid publisher country code")
        terms = " ".join(str(item.get(key, "")) for key in SEARCH_FIELDS).casefold()
        create.append((kind, identifier, checked, first, checked, layer, source_id,
                       _iso(item[DATE_KEYS[kind]]), country, terms, digest, _json(item)))
        counts[kind] += 1
    db.execute("""UPDATE intelmap_revisions SET last_seen_at = ?, source_id = ?, body = ?
                  WHERE kind = ? AND item_id = ? AND is_latest = 1""", keep, many=True)
    db.execute("""UPDATE intelmap_revisions SET last_seen_at = ?
                  WHERE kind = ? AND item_id = ? AND is_latest = 1""", observed, many=True)
    db.execute("UPDATE intelmap_revisions SET is_latest = 0 WHERE kind = ? AND item_id = ? AND is_latest = 1",
               retire, many=True)
    db.execute("INSERT INTO intelmap_revisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)", create, many=True)


def ingest(data=ROOT / "web" / "data", *, database=None):
    """Append newer validated snapshots atomically. Return new revision counts."""
    from tools.ci.validate_static_site import LIMITS, decode

    snapshots = {}
    for layer in LAYERS:
        name = layer + ".json"
        with (Path(data) / name).open("rb") as stream:
            snapshots[layer] = decode(name, stream.read(LIMITS[name] + 1))
    counts = dict.fromkeys(DATE_KEYS, 0)
    with _connect(database, write=True) as db:
        for statement in SCHEMA:
            db.execute(statement)
        for layer, snapshot in snapshots.items():
            _ingest_layer(db, layer, snapshot, counts)
    return counts


def _read(database, where, params, order, limit):
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("limit must be between 1 and 100")
    sql = f"""SELECT r.kind, r.item_id, r.first_seen_at, r.revision_at, r.last_seen_at,
                     r.country, r.body, c.metadata
              FROM intelmap_revisions r JOIN intelmap_checks c
              ON r.layer = c.layer AND r.last_seen_at = c.checked_at AND r.source_id = c.source_id
              WHERE {where} ORDER BY {order} LIMIT ?"""
    results = []
    with _connect(database) as db:
        if db is None:
            return []
        for kind, identifier, first, revision, last, country, body, metadata in db.execute(sql, (*params, limit)):
            item, source = json.loads(body), json.loads(metadata)
            results.append({
                "kind": kind, "id": identifier, "date": item[DATE_KEYS[kind]], "country": country,
                "geography": "publisher_coverage" if kind in LAYERS["feed"] else "event",
                "first_seen_at": first.replace("+00:00", "Z"), "revision_at": revision.replace("+00:00", "Z"),
                "last_seen_at": last.replace("+00:00", "Z"), "checked_at": source.get("checked_at"),
                "status": "stale" if item.get("cached") else source["status"], "source": source, "item": item,
            })
    return results


def search(*, kind=None, country=None, query="", since=None, limit=50, database=None):
    """Latest version per ID, including items that have left the rolling feed."""
    clauses, params = ["r.is_latest = 1"], []
    if kind is not None:
        if kind not in DATE_KEYS:
            raise ValueError("Invalid kind")
        clauses.append("r.kind = ?")
        params.append(kind)
    if country is not None:
        if not isinstance(country, str) or not re.fullmatch("[a-zA-Z]{2}", country):
            raise ValueError("Expected a two-letter publisher country code")
        clauses.append("r.country = ?")
        params.append(country.upper())
    if since is not None:
        clauses.append("r.date_key >= ?")
        params.append(_iso(since))
    if not isinstance(query, str) or len(query) > 256 or "\x00" in query:
        raise ValueError("Invalid history search text")
    if query.strip():
        clauses.append("r.terms LIKE ? ESCAPE '!'")
        literal = query.strip().casefold().replace("!", "!!").replace("%", "!%").replace("_", "!_")
        params.append("%" + literal + "%")
    return _read(database, " AND ".join(clauses), params, "r.date_key DESC, r.kind, r.item_id", limit)


def timeline(kind, item_id, *, limit=50, database=None):
    """Most recently observed revision first. Checks alone do not add revisions."""
    if kind not in DATE_KEYS or not isinstance(item_id, str) or not 1 <= len(item_id) <= 256 or "\x00" in item_id:
        raise ValueError("Invalid history item")
    return _read(database, "r.kind = ? AND r.item_id = ?", [kind, item_id], "r.revision_at DESC", limit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("ingest",))
    parser.add_argument("--data", type=Path, default=ROOT / "web" / "data")
    parser.add_argument("--database", type=Path, help="Private SQLite path, overrides INTELMAP_DATABASE_URL")
    args = parser.parse_args()
    try:
        print(json.dumps(ingest(args.data, database=args.database), sort_keys=True))
    except (OSError, ValueError, TypeError, KeyError, RuntimeError, sqlite3.Error) as error:
        parser.exit(1, f"History ingest failed ({type(error).__name__}). Check snapshots and database settings.\n")


if __name__ == "__main__":
    main()
