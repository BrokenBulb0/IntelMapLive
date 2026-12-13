import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import national
import newsroom


CHECKED = "2026-12-13T00:00:00Z"
ECUADOR = {"country": "Ecuador", "language": "Spanish; Castilian",
           "posted_date": "2026-12-11T08:33:00", "title": "Comunicado oficial",
           "url": "https://www.cancilleria.gob.ec/2026/12/11/comunicado/"}


def response(*rows, failed=0):
    return json.dumps({"timed_out": False, "_shards": {"failed": failed},
                       "hits": {"hits": [{"_source": row} for row in rows]}}).encode()


class StatementTests(unittest.TestCase):
    def test_local_feeds_retain_spanish_headline_author_and_day(self):
        source = next(s for s in newsroom.SOURCES if s.id == "inec-ec")
        feed = b' \n<?xml version="1.0"?><rss><channel><item><title>Informe mensual</title><creator>INEC</creator><link>https://www.ecuadorencifras.gob.ec/noticia/</link><pubDate>Fri, 11 Dec 2026 14:00:00 GMT</pubDate><description>Body</description></item></channel></rss>'
        with patch.object(newsroom, "download", return_value=feed) as request, patch.object(newsroom, "SOURCES", (source,)):
            first = newsroom.build_snapshot({}, [], CHECKED)
            repeated = newsroom.build_snapshot(first, [], "2026-12-13T00:30:00Z")
        request.assert_called_once()
        self.assertEqual(first["items"], repeated["items"])
        self.assertEqual(repeated["sources"][0]["checked_at"], CHECKED)
        story, = first["items"]
        self.assertEqual((story["language"], story["country_code"], story["author"]), ("es", "EC", "INEC"))
        self.assertEqual(story["summary"], "")
        self.assertEqual(story["published_at"], "2026-12-11T14:00:00Z")

    def test_archive_is_explicit_and_never_masquerades_as_a_current_report(self):
        address = {"url": "https://www.youtube.com/watch?v=CJEYdiX0FLE", "session": 81,
                   "speaker": "Delegate", "role": "Representative", "published_at": "2026-09-23"}
        with TemporaryDirectory() as tmp, patch.object(newsroom, "ROOT", Path(tmp)):
            archive = Path(tmp) / "editorial/national-addresses.json"
            archive.parent.mkdir()
            archive.write_text(json.dumps({"BI": address}))
            with patch.object(newsroom, "SOURCES", (newsroom.SOURCES[0],)), patch.object(newsroom, "read_official", return_value=[]):
                data = newsroom.build_snapshot({}, [], CHECKED, archive)
            item, = data["items"]
            self.assertTrue(item["archive"])
            self.assertEqual(item["published_at"], "2026-09-23")
            self.assertEqual(item["first_seen_at"], CHECKED)
            self.assertEqual(item["report_type"], "statement")
            archive.write_text(json.dumps({"BI": dict(address, url="https://example.org/news")}))
            with self.assertRaises(ValueError):
                list(national.addresses(archive, CHECKED))

    def test_all_country_points_are_valid_and_used_for_publisher_geography(self):
        self.assertEqual(len(national.COUNTRIES), 195)
        self.assertFalse(national.HOSTS.keys() - national.COUNTRIES.keys())
        for code, row in national.COUNTRIES.items():
            self.assertRegex(code, "^[A-Z]{2}$")
            self.assertEqual(national.CODES[row["issuer"]], code)
            self.assertTrue(-90 <= row["latitude"] <= 90 and -180 <= row["longitude"] <= 180)
            self.assertEqual(newsroom.JURISDICTIONS[code][0], row["name"])

    def test_dated_national_metadata_is_not_an_event_or_full_text(self):
        source = next(s for s in newsroom.SOURCES if s.id == national.SOURCE_ID)
        with patch.object(newsroom, "download", return_value=response(dict(ECUADOR, statement="private body"))) as request:
            row, = newsroom.read_official(source, CHECKED)
        request.assert_called_once_with(national.query_url(CHECKED))
        self.assertEqual((row["country_code"], row["report_type"], row["language"]), ("EC", "statement", "es"))
        self.assertEqual(row["published_at"], "2026-12-11")
        self.assertEqual(row["summary"], "")
        self.assertNotIn("private body", str(row))

    def test_rejects_mismatched_hosts_dates_and_incomplete_responses(self):
        for change in ({"country": "Peru"}, {"country": "European Union"}, {"posted_date": "2026-12-15"},
                       {"posted_date": "2026-13-01"}, {"url": "https://example.org/news"},
                       {"url": "http://www.cancilleria.gob.ec/news"}, {"title": "Go to https://example.org"}):
            with self.assertRaises(ValueError):
                national.read(response(dict(ECUADOR, **change)), CHECKED, newsroom.public_url)
        with self.assertRaises(ValueError):
            national.read(response(ECUADOR, failed=1), CHECKED, newsroom.public_url)

    def test_prior_publication_survives_partial_and_regressed_country_results(self):
        old = {"country_code": "EC", "published_at": "2026-12-11", "source_id": national.SOURCE_ID}
        for result in ([], [dict(old, published_at="2026-11-08")]):
            self.assertEqual(national.preserve_missing(result, [old]), [dict(old, cached=True)])
        new = dict(old, published_at="2026-12-12")
        self.assertEqual(national.preserve_missing([new], [old]), [new])
