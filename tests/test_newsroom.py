import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import newsroom
from conflicts import CATALOGUE_URL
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
    def test_connected_sources_cover_every_continent_and_local_language_feeds(self):
        regions = {newsroom.JURISDICTIONS[source.jurisdiction][1] for source in newsroom.SOURCES}
        for continent in ("Africa", "Asia", "Europe", "North America", "Oceania", "South America"):
            self.assertIn(continent, regions)
        sources = {source.id: source for source in newsroom.SOURCES}
        self.assertEqual(sources["pib-hi"].language, "hi")
        self.assertEqual(sources["africanews-fr"].language, "fr")
        self.assertEqual(sources["agencia-brasil"].language, "pt")
        self.assertIsNotNone(newsroom.ADMIN_NOTICE.search("RIISA/RFQ 2026/27:169"))
        self.assertIsNotNone(newsroom.ADMIN_NOTICE.search("Fiji Development Bank Tender Result 03-12-2026"))
        self.assertIsNone(newsroom.ADMIN_NOTICE.search("Japan approves a new naval defense programme"))

    def test_foreign_publisher_headline_keeps_original_language_and_links_media(self):
        source = newsroom.Source("fixture-pt", "Fixture", "https://example.org/rss", "https://example.org",
                                 "BR", "World", ("example.org",), "publisher", language="pt")
        rss = """<rss><channel>
          <item><title>Exemplo de notícia internacional</title><link>https://example.org/story</link>
            <pubDate>Tue, 14 Nov 2023 12:00:00 GMT</pubDate>
            <enclosure url="https://example.org/story.jpg" type="image/jpeg"/></item>
          <item><title>RFQ-2026-9</title><link>https://example.org/rfq</link>
            <pubDate>Tue, 14 Nov 2023 13:00:00 GMT</pubDate></item>
        </channel></rss>""".encode()
        with patch.object(newsroom, "download", return_value=rss):
            rows = newsroom.read_official(source, STAMP)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["language"], "pt")
        self.assertEqual(rows[0]["summary"], "")
        self.assertEqual(rows[0]["media_links"], [{"kind": "image", "url": "https://example.org/story.jpg", "title": ""}])

    def test_africanews_http_article_links_are_upgraded_to_https(self):
        source = next(source for source in newsroom.SOURCES if source.id == "africanews-fr")
        rss = b"""<rss><channel><item><title>Actualite africaine</title>
          <link>http://fr.africanews.com/2026/12/09/article-test/</link>
          <pubDate>Wed, 09 Dec 2026 12:00:00 GMT</pubDate></item></channel></rss>"""
        with patch.object(newsroom, "download", return_value=rss):
            rows = newsroom.read_official(source, "2026-12-10T00:00:00Z")
        self.assertEqual(rows[0]["url"], "https://fr.africanews.com/2026/12/09/article-test/")
        self.assertEqual(rows[0]["language"], "fr")

    def test_hindi_pib_date_fallback_reads_only_the_official_release_date(self):
        source = next(source for source in newsroom.SOURCES if source.id == "pib-hi")
        rss = """<rss><channel><item><title>हिंदी समाचार शीर्षक</title>
          <link>https://pib.gov.in/PressReleaseIframePage.aspx?PRID=2347569</link></item></channel></rss>""".encode("utf-8")
        release = "<html><body><span>प्रविष्टि तिथि: 09 DEC 2026 5:20PM</span><p>Release text is not copied.</p></body></html>".encode("utf-8")
        with patch.object(newsroom, "download", side_effect=[rss, release]) as mocked:
            rows = newsroom.read_official(source, "2026-12-10T00:00:00Z")
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["published_at"], "2026-12-09")
        self.assertEqual(rows[0]["time_precision"], "day")
        self.assertEqual(rows[0]["time_basis"], "published")
        self.assertEqual(rows[0]["language"], "hi")
        self.assertEqual(rows[0]["summary"], "")
        self.assertEqual(mocked.call_count, 2)

    def test_snapshot_keeps_a_reviewed_translation_when_the_original_title_is_unchanged(self):
        source = newsroom.Source("fixture-hi", "Fixture", "https://example.org/rss", "https://example.org",
                                 "IN", "Policy", ("example.org",), language="hi")
        original = newsroom.story("https://example.org/story", source.id, source.name, source.kind,
                                  "नमूना शीर्षक", "", STAMP, "IN", "Policy", language="hi")
        translated = {**original, "title": "Sample headline", "translated": True,
                      "original_title": original["title"], "original_language": "hi",
                      "translation_model": "Xenova/opus-mt-hi-en"}
        with patch.object(newsroom, "SOURCES", (source,)), patch.object(newsroom, "read_official", return_value=[original]):
            snapshot = newsroom.build_snapshot({"items": [translated], "sources": []}, [], STAMP)
        self.assertEqual(snapshot["items"][0]["title"], "Sample headline")
        self.assertEqual(snapshot["items"][0]["original_title"], "नमूना शीर्षक")
        self.assertEqual(snapshot["items"][0]["translation_model"], "Xenova/opus-mt-hi-en")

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
            clipping = {**record, "kind": "telegram", "url": "https://t.me/GeoPWatch/7"}
            inbox.write_text(json.dumps([clipping, record]))
            ucdp_release = "https://ucdp.uu.se/downloads/candidateged/GEDEvent_v23_0_10.csv"
            def download(url, max_bytes=None):
                if url == USGS_FEED:
                    return json.dumps(catalogue())
                if url == CATALOGUE_URL:
                    return f'<a href="{ucdp_release}">October</a>'
                if url == ucdp_release:
                    return (b"id,type_of_violence,conflict_name,side_a,side_b,latitude,longitude,country,region,"
                            b"date_start,date_end,date_prec,where_prec,best,low,high\n"
                            b"17,1,Fixture conflict,A,B,-9,-39,Example,Americas,2023-10-14,2023-10-15,2,1,4,2,7\n")
                return rss
            with patch.multiple(newsroom, ROOT=root, FEED=feed, EDITORIAL=root / "batch.json", SOURCES=(source,)), patch.object(newsroom, "utc_string", return_value=STAMP):
                with patch.object(newsroom, "download", side_effect=download):
                    self.assertTrue(newsroom.refresh())
                original = json.loads(feed.read_text())
                self.assertNotIn("t.me/", json.dumps(original))
                self.assertFalse(any(source["kind"] == "telegram" for source in original["sources"]))
                lead, = original["items"]
                self.assertEqual(lead["sectors"], ["Finance"])
                self.assertEqual(lead["coverage"][0]["url"], record["url"])
                conflict_path = feed.with_name("conflicts.json")
                self.assertEqual(json.loads(conflict_path.read_text())["status"], "ok")
                def partial_download(url, **kwargs):
                    if url == CATALOGUE_URL:
                        raise OSError("UCDP offline")
                    return download(url, **kwargs)
                with patch.object(newsroom, "download", side_effect=partial_download):
                    self.assertFalse(newsroom.refresh())
                self.assertEqual(json.loads(conflict_path.read_text())["status"], "stale")
                self.assertEqual(json.loads(feed.with_name("earthquakes.json").read_text())["status"], "ok")
                self.assertEqual(json.loads(feed.read_text())["sources"][0]["status"], "ok")
                with patch.object(newsroom, "download", side_effect=OSError("offline fixture")):
                    self.assertFalse(newsroom.refresh())
                latest = json.loads(feed.read_text())
                self.assertEqual(latest["items"], original["items"])
                self.assertEqual(latest["sources"][0]["status"], "stale")
                self.assertEqual(json.loads(feed.with_name("earthquakes.json").read_text())["status"], "stale")
