from dataclasses import replace
import unittest
from unittest.mock import patch

import newsroom


FAA = next(source for source in newsroom.SOURCES if source.id == "faa")
CHECKED = "2026-11-15T23:30:00Z"


def read(dates, source=FAA):
    items = "".join(
        f"<item><title>Release {i}</title><link>https://www.faa.gov/newsroom/{i}</link>"
        f"<pubDate>{date}</pubDate></item>" for i, date in enumerate(dates)
    )
    with patch.object(newsroom, "download", return_value=f"<rss><channel>{items}</channel></rss>"):
        return newsroom.read_official(source, CHECKED)


class AviationDateTests(unittest.TestCase):
    def test_calendar_days_use_only_the_precision_supplied(self):
        rows = read(["November 15, 2026", "November 16, 2026", "not dated"])
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["published_at"], "2026-11-15")
        self.assertEqual(rows[0]["time_precision"], "day")

    def test_precise_times_and_other_sources_keep_strict_timezone_handling(self):
        row, = read(["Sun, 15 Nov 2026 15:15:00 -0500", "2026-11-15T09:18:00"])
        self.assertEqual(row["published_at"], "2026-11-15T20:15:00Z")
        self.assertNotEqual(row.get("time_precision"), "day")
        with self.assertRaisesRegex(ValueError, "No dated reports"):
            read(["November 15, 2026"], replace(FAA, calendar_date_format=""))
