import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from conflicts import SOURCE_URL
from tools.ci import validate_static_site as site


FIRST = "2025-12-10T15:00:00Z"
NEXT = "2025-12-10T15:30:00Z"


def feed(checked):
    source = {"id": "fed", "kind": "official", "status": "ok", "checked_at": checked,
              "url": "https://www.federalreserve.gov/", "updated_at": checked}
    item = {"id": "a", "title": "Release", "summary": "", "source_id": "fed", "kind": "official",
            "published_at": "2025-12-10", "url": source["url"] + "news", "first_seen_at": FIRST,
            "latitude": None, "longitude": None}
    return {"version": 1, "checked_at": checked, "updated_at": checked, "sources": [source], "items": [item]}


def conflicts(checked):
    return {"version": 1, "source_id": "ucdp-candidate", "source_url": SOURCE_URL,
            "status": "ok", "checked_at": checked, "updated_at": checked,
            "release_version": "25.0.10", "release_url": SOURCE_URL + "candidateged/GEDEvent_v25_0_10.csv",
            "items": [{"id": str(i), "latitude": lat, "longitude": lon,
                       "date_start": "2025-10-10", "date_end": "2025-10-10"}
                      for i, (lat, lon) in enumerate([(13, 42), (-12, -77)])]}


class StaticSiteTests(unittest.TestCase):
    def test_restore_valid_newer_feed_preserves_first_seen(self):
        with TemporaryDirectory() as tmp, patch.object(site, "urlopen") as request:
            directory = Path(tmp)
            response = request.return_value.__enter__.return_value
            response.geturl.return_value = site.PUBLISHED + "feed.json"
            response.status = 200
            response.read.return_value = json.dumps(feed(NEXT)).encode()
            site.restore("feed.json", feed(FIRST), directory)
            restored = json.loads((directory / "feed.json").read_bytes())
            self.assertEqual(restored["checked_at"], NEXT)
            self.assertEqual(restored["items"][0]["first_seen_at"], FIRST)
            self.assertFalse(site.should_restore("feed.json", restored, feed(FIRST)))
            self.assertFalse(site.should_restore("feed.json", restored, feed("2999-01-01T00:00:00Z")))

    def test_untrusted_or_failed_restore_leaves_file_untouched(self):
        with TemporaryDirectory() as tmp, patch.object(site, "urlopen") as request:
            directory = Path(tmp)
            path = directory / "feed.json"
            bundled = json.dumps(feed(FIRST)).encode()
            path.write_bytes(bundled)
            response = request.return_value.__enter__.return_value
            response.status = 200
            response.geturl.return_value = "https://example.org/feed.json"
            response.read.return_value = json.dumps(feed(NEXT)).encode()
            site.restore("feed.json", feed(FIRST), directory)
            response.read.assert_not_called()
            response.geturl.return_value = site.PUBLISHED + "feed.json"
            response.read.return_value = b"{}"
            site.restore("feed.json", feed(FIRST), directory)
            request.side_effect = OSError("offline")
            site.restore("feed.json", feed(FIRST), directory)
            self.assertEqual(path.read_bytes(), bundled)

    def test_block_telegram_and_unexpected_publisher_hosts_in_grouped_coverage(self):
        for kind, url in (("telegram", "https://t.me/channel/2"), ("official", "https://example.org/")):
            data = feed(NEXT)
            lead = data["items"][0]
            lead["coverage"] = [dict(lead, id="b", url=url, kind=kind)]
            with self.assertRaises(ValueError):
                site.decode("feed.json", json.dumps(data).encode())

    def test_incomplete_legacy_release_does_not_replace_signed_coordinates(self):
        local = site.decode("conflicts.json", json.dumps(conflicts(FIRST)).encode())
        remote = conflicts(NEXT)
        remote["items"].pop()
        self.assertFalse(site.should_restore("conflicts.json", local, remote))
        remote["release_version"] = "25.0.11"
        self.assertTrue(site.should_restore("conflicts.json", local, remote))
        remote["release_version"] = "25.0.9"
        self.assertFalse(site.should_restore("conflicts.json", local, remote))

    def test_reject_out_of_range_coordinates_and_inverted_dates(self):
        for changes in ({"latitude": -91}, {"longitude": 181}, {"latitude": None}, {"date_start": "2025-11-01"}):
            data = conflicts(FIRST)
            data["items"][0].update(changes)
            with self.assertRaises(ValueError):
                site.decode("conflicts.json", json.dumps(data).encode())
