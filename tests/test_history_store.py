"""Offline archive contract and optional integration with a disposable PostgreSQL DB."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from uuid import uuid4

from conflicts import SOURCE_URL
from earthquakes import USGS_FEED
import history_store as history


FIRST = "2026-10-23T12:00:00Z"
SECOND = "2026-10-23T13:00:00Z"
THIRD = "2026-10-23T14:00:00Z"


def snapshots():
    common = dict(version=1, checked_at=FIRST, updated_at=FIRST, status="ok")
    source = dict(common, id="inec-ec", kind="official", url="https://www.ecuadorencifras.gob.ec/")
    curated = dict(id="archive", status="curated", kind="official", url="https://example.org/")
    report = dict(id="lead", title="Prices", original_title="Índice 12%_!", summary="", translated=True,
                  country_code="EC", latitude=-1, longitude=-78, kind="official", source_id=source["id"],
                  url=source["url"] + "a", published_at="2026-10-23T10:30:00Z", first_seen_at=FIRST)
    statement = dict(id="speech", title="Address", summary="", country_code="MX", source_id="archive",
                     kind="official", report_type="statement", url="https://example.org/statement",
                     published_at="2026-10-20", first_seen_at=FIRST)
    report["coverage"] = [dict(report, id="other", url=source["url"] + "b")]
    conflict = dict(id="500", date_start="2026-10-19", date_end="2026-10-20", country="Ecuador",
                    latitude=-2, longitude=-79, date_precision=2, location_precision=3)
    quake = dict(id="us001", occurred_at="2026-10-23T10:00:00Z", updated_at=FIRST, magnitude=4.2,
                 depth_km=2, latitude=-3, longitude=-77, url="https://earthquake.usgs.gov/earthquakes/eventpage/us001")
    return {
        "feed": dict(common, sources=[source, curated], items=[report, statement]),
        "conflicts": dict(common, items=[conflict], source_id="ucdp-candidate", source_url=SOURCE_URL,
                          release_version="26.0.10", release_url=SOURCE_URL + "candidateged/GEDEvent_v26_0_10.csv"),
        "earthquakes": dict(common, items=[quake], source="USGS", source_url=USGS_FEED),
    }


class HistoryTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        self.db = self.data / "private" / "archive.sqlite3"
        self.snapshots = snapshots()
        self.feed = self.snapshots["feed"]

    def ingest(self):
        for layer, snapshot in self.snapshots.items():
            (self.data / (layer + ".json")).write_text(json.dumps(snapshot), encoding="utf-8")
        return history.ingest(self.data, database=self.db)

    def search(self, **options):
        return history.search(database=self.db, **options)

    def timeline(self, kind="report", item_id="lead", **options):
        return history.timeline(kind, item_id, database=self.db, **options)

    def test_ingest_search_and_revisions(self):
        self.assertEqual(self.ingest(), {"report": 2, "statement": 1, "earthquake": 1, "conflict": 1})
        self.assertFalse(any(self.ingest().values()))
        rows = self.search(kind="report", country="ec", query="ÍNDICE 12%_!", since="2026-10-23")
        self.assertEqual([r["id"] for r in rows], ["lead", "other"])
        self.assertEqual(rows[1]["item"]["group_id"], "lead")
        self.assertEqual(rows[0]["geography"], "publisher_coverage")
        self.assertEqual(rows[0]["item"]["original_title"], "Índice 12%_!")
        self.assertEqual(self.search(query="%", limit=1), rows[:1])
        self.assertEqual(self.search(query="_' OR 1=1 --"), [])
        self.assertEqual(self.search(since="2026-10-23T06:00:00-05:00"), [])
        self.feed["checked_at"] = SECOND
        self.feed["items"][0].update(title="Correction", first_seen_at=SECOND)
        self.assertEqual(self.ingest()["report"], 1)
        versions = self.timeline()
        self.assertEqual([r["item"]["title"] for r in versions], ["Correction", "Prices"])
        self.assertEqual(versions[0]["first_seen_at"], FIRST)
        self.assertEqual(versions[0]["last_seen_at"], SECOND)
        self.assertEqual(versions[0]["revision_at"], SECOND)
        self.assertEqual(versions[0]["checked_at"], FIRST)
        self.assertEqual(self.timeline(limit=1), versions[:1])
        self.assertEqual(len(self.search()), 5)
        self.assertEqual(self.search(query="Correction"), versions[:1])

    def test_geographic_precision_and_source_dates(self):
        self.ingest()
        self.assertEqual(self.search(country="EC", kind="conflict"), [])
        event, = self.search(query="Ecuador")
        self.assertEqual(event["geography"], "event")
        self.assertEqual(event["item"]["location_precision"], 3)
        self.assertEqual(event["item"]["date_start"], "2026-10-19")
        self.assertEqual(event["date"], "2026-10-20")
        self.assertEqual(event["source"]["release_version"], "26.0.10")
        statement, = self.search(country="MX")
        self.assertEqual(statement["kind"], "statement")
        self.assertIsNone(statement["checked_at"])
        self.assertEqual(statement["status"], "curated")
        self.assertEqual(statement["date"], "2026-10-20")

    def test_status_updates_do_not_duplicate_reports_or_retime_events(self):
        self.ingest()
        self.feed["checked_at"] = SECOND
        self.feed["sources"][0].update(checked_at=SECOND, status="stale")
        self.feed["items"][0].update(collected_at=SECOND, cached=True)
        self.snapshots["earthquakes"].update(checked_at=SECOND, status="stale")
        self.assertFalse(any(self.ingest().values()))
        story, = self.timeline()
        self.assertEqual(story["status"], "stale")
        self.assertEqual(story["revision_at"], FIRST)
        self.assertEqual(story["checked_at"], SECOND)
        self.assertEqual(story["source"]["updated_at"], FIRST)
        quake, = self.timeline("earthquake", "us001")
        self.assertEqual(quake["status"], "stale")
        self.assertEqual(quake["date"], "2026-10-23T10:00:00Z")
        self.feed.update(checked_at=THIRD, items=[])
        self.assertFalse(any(self.ingest().values()))
        self.snapshots = snapshots()
        self.assertFalse(any(self.ingest().values()))
        self.assertEqual(self.timeline(), [story])

    def test_invalid_snapshots_and_conflicting_ids_preserve_history(self):
        self.ingest()
        self.feed.update(checked_at=SECOND)
        self.feed["items"][0]["title"] = "Correction"
        quake = self.snapshots["earthquakes"]["items"][0]
        quake["latitude"] = 91
        with self.assertRaises(ValueError):
            self.ingest()
        self.assertEqual(self.timeline()[0]["item"]["title"], "Prices")
        quake["latitude"] = -3
        self.feed["items"][0]["coverage"][0]["id"] = "lead"
        with self.assertRaises(ValueError):
            self.ingest()
        self.feed["items"][0].pop("coverage")
        self.assertEqual(self.ingest()["report"], 1)

    def test_query_bounds_and_storage_location(self):
        self.assertEqual(self.search(), [])
        self.assertFalse(self.db.exists())
        for args in ({"kind": "story"}, {"country": "MEX"}, {"limit": 0}, {"limit": True},
                     {"limit": 101}, {"since": "2026-02-31"}, {"since": "2026-02-02T00:00:00"},
                     {"query": "x" * 257}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                self.search(**args)
        with self.assertRaises(ValueError):
            history.search(database=history.ROOT / "web" / "public.db")
        with patch.dict(os.environ, INTELMAP_DATABASE_URL="invalid"):
            self.assertEqual(self.ingest()["statement"], 1)
            with self.assertRaises(ValueError):
                history.search()

    @unittest.skipUnless(os.getenv("INTELMAP_TEST_DATABASE_URL"), "Requires disposable PostgreSQL")
    def test_postgres(self):
        import psycopg

        url = os.environ["INTELMAP_TEST_DATABASE_URL"]
        schema = "history_test_" + uuid4().hex
        with psycopg.connect(url, autocommit=True) as admin:
            admin.execute(f"CREATE SCHEMA {schema}")
            try:
                self.db = None
                with patch.dict(os.environ, INTELMAP_DATABASE_URL=url, PGOPTIONS=f"-csearch_path={schema}"):
                    self.test_ingest_search_and_revisions()
            finally:
                admin.execute(f"DROP SCHEMA {schema} CASCADE")
