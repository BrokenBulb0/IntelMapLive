import unittest
from unittest.mock import patch
from urllib.parse import urlsplit

import national
import newsroom
from local_publishers import LOCAL_PUBLISHERS


CHECKED = "2026-12-13T22:00:00Z"


class LocalPublisherTests(unittest.TestCase):
    def test_local_sources_have_unique_feeds_and_first_party_hosts(self):
        self.assertEqual(len(newsroom.LOCAL), len(LOCAL_PUBLISHERS))
        self.assertEqual(len({p["feed"] for p in LOCAL_PUBLISHERS}), len(LOCAL_PUBLISHERS))
        for publisher in LOCAL_PUBLISHERS:
            with self.subTest(source=publisher["id"]):
                for field in ("url", "feed", "terms"):
                    self.assertEqual(newsroom.public_url(publisher[field]), publisher[field])
                self.assertEqual(publisher["hosts"], (urlsplit(publisher["feed"]).hostname,))
                self.assertEqual(publisher["hosts"], (urlsplit(publisher["url"]).hostname,))

    def test_first_party_headlines_keep_local_language_credits_and_publication_time(self):
        # Representative RSS formats. The Surinamese channel declares an English
        # CMS locale even when the ministry issues its headlines in Dutch.
        cases = (
            ("cbs-nl", "NL", "nl", "Fri, 11 Dec 2026 06:30:00 +01:00", "2026-12-11T05:30:00Z"),
            ("gov-sr", "SR", "nl", "Sat, 12 Dec 2026 00:16:26 +0000", "2026-12-12T00:16:26Z"),
            ("presidencia-do", "DO", "es", "Sun, 13 Dec 2026 19:34:41 +0000", "2026-12-13T19:34:41Z"),
            ("dof-ph", "PH", "en", "Thu, 10 Dec 2026 02:22:18 +0000", "2026-12-10T02:22:18Z"),
            ("moncloa-es", "ES", "es", "<![CDATA[Thu, 10 Dec 2026 11:48:00 GMT]]>", "2026-12-10T11:48:00Z"),
        )
        for source_id, country, language, date, expected in cases:
            with self.subTest(source=source_id):
                source = next(s for s in newsroom.SOURCES if s.id == source_id)
                title = {"nl": "Nieuws over financiën", "es": "Informe económico", "en": "Finance news"}[language]
                url = f"https://{source.hosts[0]}/news/report"
                feed = f"""<rss xmlns:dc="http://purl.org/dc/elements/1.1/">
                  <channel><language>en-US</language><item>
                    <title>{title}</title><dc:creator>Press office</dc:creator>
                    <link>{url}</link><pubDate>{date}</pubDate>
                    <description>Do not publish the article.</description>
                  </item></channel></rss>""".encode()
                with patch.object(newsroom, "download", return_value=feed):
                    item, = newsroom.read_official(source, CHECKED)
                self.assertEqual((item["title"], item["language"], item["summary"]), (title, language, ""))
                self.assertEqual((item["published_at"], item["time_basis"]), (expected, "published"))
                self.assertEqual((item["country_code"], item["location_label"]),
                                 (country, national.COUNTRIES[country]["name"]))
                self.assertEqual((item["author"], item["source_name"], item["url"]), ("Press office", source.name, url))
                self.assertEqual(item["terms_url"], newsroom.LOCAL[source_id]["terms"])
                self.assertTrue(item["role"] and item["license"])

    def test_rss_date_offset_keeps_summer_time_and_rejects_missing_timezone(self):
        self.assertEqual(newsroom.parse_date("Wed, 01 Jul 2026 01:30:00 +02:00"), "2026-06-30T23:30:00Z")
        with self.assertRaises(ValueError):
            newsroom.parse_date("Fri, 11 Dec 2026 06:30:00")

    def test_local_feed_rejects_foreign_host_and_invalid_publication_times(self):
        source = next(s for s in newsroom.SOURCES if s.id == "cbs-nl")
        for host, date in (("www.cbs.nl.example.org", "Fri, 11 Dec 2026 06:30:00 +01:00"),
                           ("www.cbs.nl", "Mon, 14 Dec 2026 06:30:00 +01:00"), ("www.cbs.nl", "")):
            with self.subTest(host=host, date=date):
                feed = f"""<rss><channel><item><title>Nieuws</title><link>https://{host}/nieuws</link>
                  <pubDate>{date}</pubDate></item></channel></rss>""".encode()
                with patch.object(newsroom, "download", return_value=feed), self.assertRaisesRegex(ValueError, "No dated"):
                    newsroom.read_official(source, CHECKED)
