import csv
import io
import unittest

import conflicts


CHECKED = "2026-12-08T17:45:00Z"
MONTHLY_CATALOGUE = """
<a href="/downloads/candidateged/GEDEvent_v26_0_9.csv">September</a>
<a href="/downloads/candidateged/GEDEvent_v26_0_10.csv">October</a>
<a href="/downloads/candidateged/GEDEvent_v26_01_26_09.csv">Quarterly</a>
"""
FIELDS = sorted(conflicts.REQUIRED_COLUMNS | {
    "code_status", "source_article", "source_original", "number_of_sources", "event_clarity",
    "where_description", "adm_1",
})


def row(identifier, start, end, **overrides):
    values = {
        "id": identifier,
        "type_of_violence": "1",
        "conflict_name": "Example conflict",
        "side_a": "State A",
        "side_b": "Group B",
        "latitude": "12.5",
        "longitude": "44.2",
        "country": "Exampleland",
        "region": "Africa",
        "date_start": start,
        "date_end": end,
        "date_prec": "2",
        "where_prec": "3",
        "best": "4",
        "low": "2",
        "high": "7",
        "code_status": "Clear",
        "source_article": '"Reuters,2026-11-05,First reference";"BBC,2026-11-06,Second reference"',
        "source_original": "Local authority",
        "number_of_sources": "2",
        "event_clarity": "1",
        "where_description": "North district",
        "adm_1": "North province",
    }
    values.update(overrides)
    return values


def csv_bytes(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


class ConflictSnapshotTests(unittest.TestCase):
    def test_selects_latest_monthly_file_and_preserves_precision_and_references(self):
        calls = []

        def download(url, max_bytes=None):
            calls.append((url, max_bytes))
            if url == conflicts.CATALOGUE_URL:
                return MONTHLY_CATALOGUE
            return csv_bytes([
                row("17", "2026-11-05", "2026-11-06"),
                row("16", "2026-06-10", "2026-06-10"),
                row("15", "2026-11-05", "2026-11-05", latitude="91"),
            ])

        snapshot = conflicts.conflict_snapshot({}, CHECKED, download)

        self.assertEqual(snapshot["status"], "ok")
        self.assertEqual(snapshot["release_version"], "26.0.10")
        self.assertEqual(snapshot["release_url"], "https://ucdp.uu.se/downloads/candidateged/GEDEvent_v26_0_10.csv")
        self.assertEqual(len(snapshot["items"]), 1)
        event = snapshot["items"][0]
        self.assertEqual(event["id"], "17")
        self.assertEqual(event["date_precision"], 2)
        self.assertEqual(event["location_precision"], 3)
        self.assertEqual(event["source_references"], [
            "Reuters,2026-11-05,First reference",
            "BBC,2026-11-06,Second reference",
        ])
        self.assertEqual(event["source_original"], "Local authority")
        self.assertEqual(calls[-1][1], conflicts.MAX_CSV_BYTES)

    def test_failed_refresh_returns_last_good_snapshot_as_stale(self):
        previous = {
            "items": [{"id": "17"}],
            "release_version": "26.0.9",
            "release_url": "https://ucdp.uu.se/downloads/candidateged/GEDEvent_v26_0_9.csv",
            "coverage_from": "2026-10-01",
            "coverage_to": "2026-10-31",
            "updated_at": "2026-11-08T12:00:00Z",
        }

        snapshot = conflicts.conflict_snapshot(previous, CHECKED, lambda url: "<html>No monthly release link</html>")

        self.assertEqual(snapshot["status"], "stale")
        self.assertEqual(snapshot["items"], previous["items"])
        self.assertEqual(snapshot["release_version"], previous["release_version"])
        self.assertEqual(snapshot["updated_at"], previous["updated_at"])


if __name__ == "__main__":
    unittest.main()
