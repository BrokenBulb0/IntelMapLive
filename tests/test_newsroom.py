import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import newsroom
from earthquakes import USGS_FEED, earthquake_snapshot


EVENT_URL = "https://earthquake.usgs.gov/earthquakes/eventpage/test0001"
STAMP = "2023-11-14T22:13:20Z"


def catalogue():
    return {"type": "FeatureCollection", "metadata": {"generated": 1700000000000, "count": 1, "status": 200},
            "features": [{"type": "Feature", "id": "test0001",
                          "properties": {"type": "earthquake", "place": "Test region", "mag": 4.8,
                                         "time": 1699990000000, "updated": 1699999999000, "url": EVENT_URL},
                          "geometry": {"type": "Point", "coordinates": [-65, -15, 40]}}]}


class NewsroomTests(unittest.TestCase):
    def test_catalogue_handles_revisions_outages_and_valid_empty_week(self):
        data = catalogue()
        current = earthquake_snapshot({}, STAMP, lambda _: json.dumps(data))
        self.assertEqual(current["status"], "ok")
        event = current["items"][0]
        self.assertEqual((event["latitude"], event["longitude"], event["depth_km"]), (-15, -65, 40))
        self.assertNotEqual(event["occurred_at"], event["updated_at"])
        data["features"] = []
        stale = earthquake_snapshot(current, STAMP, lambda _: json.dumps(data))
        self.assertEqual((stale["status"], stale["items"]), ("stale", current["items"]))
        data["metadata"]["count"] = 0
        empty = earthquake_snapshot(stale, STAMP, lambda _: json.dumps(data))
        self.assertEqual((empty["status"], empty["items"]), ("ok", []))

    def test_refresh_loads_imports_groups_sources_and_preserves_last_good_news(self):
        source = newsroom.Source("fixture", "News", "https://example.org/rss", "https://example.org",
                                 "US", "Economy", ("example.org",))
        rss = b"<rss><channel><item><title>Bank statistics</title><link>https://example.org/banks</link><pubDate>Tue, 14 Nov 2023 12:00:00 GMT</pubDate></item></channel></rss>"
        record = {"kind": "publisher", "source_name": "Second paper", "url": "https://example.net/report",
                  "primary_url": "https://example.org/banks", "title": "Bank lending", "summary": "Reviewed analysis",
                  "published_at": STAMP, "jurisdiction": "US", "topic": "Economy", "language": "en"}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            feed = root / "web/data/feed.json"
            inbox = root / ".intelmap/telegram-posts.json"
            inbox.parent.mkdir()
            inbox.write_text(json.dumps([record]))
            def download(url):
                if url == USGS_FEED:
                    return json.dumps(catalogue())
                return rss
            with patch.multiple(newsroom, ROOT=root, FEED=feed, EDITORIAL=root / "batch.json", SOURCES=(source,)), patch.object(newsroom, "utc_string", return_value=STAMP):
                with patch.object(newsroom, "download", side_effect=download):
                    self.assertTrue(newsroom.refresh())
                original = json.loads(feed.read_text())
                lead, = original["items"]
                self.assertEqual(lead["sectors"], ["Finance"])
                self.assertEqual(lead["coverage"][0]["url"], record["url"])
                with patch.object(newsroom, "download", side_effect=OSError("offline fixture")):
                    self.assertFalse(newsroom.refresh())
                latest = json.loads(feed.read_text())
                self.assertEqual(latest["items"], original["items"])
                self.assertEqual(latest["sources"][0]["status"], "stale")
                self.assertEqual(json.loads(feed.with_name("earthquakes.json").read_text())["status"], "stale")
