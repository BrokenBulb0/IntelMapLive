import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import newsroom
import public_history as history
from tools.ci import validate_static_site as site


FIRST = "2025-12-10T16:00:00Z"
SECOND = "2025-12-11T12:00:00Z"
THIRD = "2025-12-12T12:00:00Z"


def article(slug="report", **fields):
    row = newsroom.story(f"https://www.federalreserve.gov/{slug}", "fed", "Federal Reserve", "official",
                         "Consumer credit increased", "Exclude this body", FIRST, "US", "Economy")
    row["first_seen_at"] = FIRST
    row.update(fields)
    return row


def edition(checked, *items, status="ok"):
    source = {"id": "fed", "status": status, "kind": "official", "checked_at": checked,
              "url": "https://www.federalreserve.gov/", "cadence": "Scheduled checks"}
    return {"version": 1, "checked_at": checked, "items": list(items), "sources": [source]}


def raw(data):
    return json.dumps(data, indent=2, ensure_ascii=False).encode() + b"\n"


class PublicHistoryTests(unittest.TestCase):
    def test_flatten_group_and_exclude_archives_telegram_long_copy_and_media(self):
        older = article("older", published_at="2025-12-07", time_precision="day", role="Agency",
                        license="Public domain", author="News team")
        newest = article(coverage=[older, article("legacy", kind="telegram")], media_links=[{"credit": "Desk"}])
        data = history.build(edition(FIRST, newest, article("archive", archive=True),
                                     article(url="https://t.me/channel/10")))
        self.assertEqual([r["id"] for r in data["items"]], [newest["id"], older["id"]])
        lead, other = data["items"]
        self.assertFalse({"coverage", "media", "summary", "media_links"} & lead.keys())
        self.assertEqual(lead["url"], newest["url"])
        self.assertEqual((lead["checked_at"], lead["cadence"], lead["status"]), (FIRST, "Scheduled checks", "ok"))
        self.assertEqual((other["published_at"], other["time_precision"]), ("2025-12-07", "day"))
        self.assertEqual((other["role"], other["license"], other["author"]), ("Agency", "Public domain", "News team"))
        self.assertEqual(site.decode("history.json", raw(data)), data)

    def test_source_dates_survive_disappearing_and_stale_articles_until_expiry(self):
        initial = history.build(edition(FIRST, article(), article("two")))
        later = history.build(edition(SECOND, article(), status="stale"), initial)
        rows = {r["id"]: r for r in later["items"]}
        retained = rows[article("two")["id"]]
        self.assertEqual(retained["checked_at"], FIRST)
        stale = rows[article()["id"]]
        self.assertEqual((stale["status"], stale["checked_at"], stale["published_at"]), ("stale", SECOND, FIRST))
        self.assertEqual(later["first_edition_at"], FIRST)
        self.assertEqual(history.build(edition(FIRST), later), later)
        self.assertEqual(history.build(edition("2026-01-09T16:00:01Z"), later)["items"], [])

    def test_only_revised_original_title_counts_and_earliest_observation_survives(self):
        original = article(language="es", title="Aumenta el crédito")
        previous = history.build(edition(FIRST, original))
        translated = article(language="es", original_title=original["title"], original_language="es",
                             title="Credit increased", first_seen_at=SECOND, translated=True)
        updated = history.build(edition(SECOND, translated), previous)
        self.assertEqual(updated["items"][0]["revisions"], [])
        translated["title"] = "Credit rose"
        updated = history.build(edition(SECOND, translated), updated)
        self.assertEqual(updated["items"][0]["revisions"], [])
        changed = article(title="Sube el crédito en noviembre", language="es", first_seen_at=THIRD)
        final = history.build(edition(THIRD, changed), updated)
        self.assertEqual(final["items"][0]["revisions"], [{"title": original["title"], "observed_at": SECOND}])
        self.assertEqual(final["items"][0]["first_seen_at"], FIRST)
        self.assertEqual(history.build(edition(THIRD, changed), final), final)

    def test_invalid_translation_keeps_original_without_creating_a_revision(self):
        original = article(title="Noticias", language="es")
        previous = history.build(edition(FIRST, original))
        translated = dict(original, title="Long text " * 60, translated=True,
                          original_language="es", original_title="Noticias", translation_model="model")
        data = history.build(edition(SECOND, translated), previous)
        row, = data["items"]
        self.assertEqual(row["title"], "Noticias")
        self.assertFalse(row["translated"])
        self.assertNotIn("translation_model", row)
        self.assertEqual(row["revisions"], [])
        self.assertEqual(translated["translated"], True)

    def test_row_and_utf8_byte_budgets_keep_newest_headlines(self):
        feed = edition(SECOND, article("early"), article("later", published_at=SECOND, title="更新" * 240))
        with patch.object(history, "MAX_ITEMS", 1):
            one = history.build(feed)
            self.assertTrue(one["truncated"])
            self.assertEqual(one["items"][0]["published_at"], SECOND)
        with patch.object(history, "MAX_BYTES", len(raw(one)) + 10):
            limited = history.build(feed)
            self.assertEqual(limited, one)
            self.assertLessEqual(len(raw(limited)), history.MAX_BYTES)

    def test_reject_invalid_history_before_restore(self):
        good = history.build(edition(FIRST, article()))
        for fields in ({"kind": "telegram"}, {"country_code": "XX"}, {"source_id": "unknown"},
                       {"checked_at": SECOND}, {"published_at": "2025-01-01T00:00:00Z"},
                       {"time_basis": "invented"}, {"first_seen_at": "undated"}, {"id": "wrong"},
                       {"status": "live"}, {"summary": "private"}, {"media": []}, {"archive": True},
                       {"translated": True}, {"report_type": "statement"}, {"revisions": [{"title": "incomplete"}]},
                       {"revisions": [{"title": "Revised", "observed_at": THIRD}]}):
            with self.subTest(fields=fields), self.assertRaises(ValueError):
                data = copy.deepcopy(good)
                data["items"][0].update(fields)
                site.decode("history.json", raw(data))
        for url in ("https://example.org/news", "https://t.me/posts/1"):
            data = copy.deepcopy(good)
            data["items"][0].update(url=url, id=hashlib.sha256(url.encode()).hexdigest()[:20])
            with self.assertRaises(ValueError):
                site.decode("history.json", raw(data))
        for changes in ({"first_edition_at": SECOND}, {"truncated": "false"}, {"items": good["items"] * 2}):
            with self.assertRaises(ValueError):
                site.decode("history.json", raw({**good, **changes}))

    def test_update_and_restore_leave_last_good_file_intact_on_failure(self):
        with TemporaryDirectory() as tmp, patch.object(newsroom, "ROOT", Path(tmp)):
            directory = Path(tmp)
            path = directory / "history.json"
            feed = directory / "feed.json"
            feed.write_bytes(raw(edition(FIRST, article())))
            local = history.update(directory)
            saved = path.read_bytes()
            self.assertEqual(history.update(directory), local)
            feed.write_bytes(b"{}")
            with self.assertRaises(ValueError):
                history.update(directory)
            self.assertEqual(path.read_bytes(), saved)
            remote = history.build(edition(SECOND, article("new", published_at=SECOND)), local)
            self.assertFalse(site.should_restore("history.json", local, {**remote, "first_edition_at": SECOND}))
            with patch.object(site, "urlopen") as request:
                response = request.return_value.__enter__.return_value
                response.geturl.return_value = site.PUBLISHED + "history.json"
                response.status = 200
                response.read.return_value = raw({**remote, "truncated": None})
                self.assertEqual(site.restore("history.json", local, directory), local)
                self.assertEqual(path.read_bytes(), saved)
                response.read.return_value = raw(remote)
                self.assertEqual(site.restore("history.json", local, directory), remote)
                self.assertEqual(site.decode("history.json", path.read_bytes()), remote)


if __name__ == "__main__":
    unittest.main()
