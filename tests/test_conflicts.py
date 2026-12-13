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


def release_download(rows, catalogue=MONTHLY_CATALOGUE):
    content = csv_bytes(rows)

    def download(url, max_bytes=None):
        return catalogue if url == conflicts.CATALOGUE_URL else content

    return download


class ConflictSnapshotTests(unittest.TestCase):
    def test_preserves_signed_coordinates_and_rejects_out_of_range_points(self):
        valid = [(15, 75), (15, -75), (-15, 75), (-15, -75),
                 (0, 0), (-90, -180), (90, 180)]
        invalid = [(-90.01, 0), (90.01, 0), (0, -180.01), (0, 180.01),
                   ("nan", 0), (0, "inf")]
        rows = [row(str(index), "2026-10-15", "2026-10-15", latitude=lat, longitude=lon, low="-1")
                for index, (lat, lon) in enumerate(valid + invalid, start=1)]

        snapshot = conflicts.conflict_snapshot({}, CHECKED, release_download(rows))
        self.assertEqual(snapshot["status"], "ok")
        self.assertCountEqual([(item["latitude"], item["longitude"]) for item in snapshot["items"]], valid)
        self.assertTrue(all(item["fatalities_low"] is None for item in snapshot["items"]))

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

    def test_same_release_and_items_keep_update_time_after_outage(self):
        original = row("17", "2026-11-04", "2026-11-06")
        older = row("16", "2026-10-03", "2026-10-05")
        next_check = "2026-12-09T12:00:00Z"
        rows = [original, older]
        first = conflicts.conflict_snapshot({}, CHECKED, release_download(rows))
        stale = conflicts.conflict_snapshot(first, next_check, release_download([]))
        checked = conflicts.conflict_snapshot(stale, next_check, release_download(rows[::-1]))

        self.assertEqual(checked["status"], "ok")
        self.assertEqual(checked["checked_at"], next_check)
        self.assertEqual(checked["updated_at"], CHECKED)
        self.assertEqual((checked["coverage_from"], checked["coverage_to"]), ("2026-10-05", "2026-11-06"))

        revised = conflicts.conflict_snapshot(first, next_check, release_download([{**original, "best": "5"}, older]))
        self.assertEqual((revised["status"], revised["updated_at"]), ("ok", next_check))
        self.assertEqual(revised["items"][0]["fatalities_best"], 5)

        newer = release_download(rows, "/downloads/candidateged/GEDEvent_v26_0_11.csv")
        new_edition = conflicts.conflict_snapshot(first, next_check, newer)
        self.assertEqual((new_edition["release_version"], new_edition["updated_at"]), ("26.0.11", next_check))

    def test_unusable_or_older_release_preserves_last_good_records(self):
        good = row("17", "2026-11-04", "2026-11-06")
        first = conflicts.conflict_snapshot({}, CHECKED, release_download([good]))
        next_check = "2026-12-09T12:00:00Z"
        failures = {
            "empty": release_download([]),
            "out of window": release_download([{**good, "date_end": "2025-12-01", "date_start": "2025-12-01"}]),
            "reversed dates": release_download([{**good, "date_start": "2026-11-07"}]),
            "unusable coordinates": release_download([{**good, "latitude": "100"}]),
            "duplicate IDs": release_download([good, {**good, "id": "017", "best": "9"}]),
            "invalid month": release_download([good], "/downloads/candidateged/GEDEvent_v26_0_13.csv"),
            "older release": release_download([good], "/downloads/candidateged/GEDEvent_v26_0_9.csv"),
        }
        for case, download in failures.items():
            with self.subTest(case=case):
                cached = conflicts.conflict_snapshot(first, next_check, download)
                self.assertEqual(cached, {**first, "status": "stale", "checked_at": next_check})
        unavailable = conflicts.conflict_snapshot({}, next_check, release_download([]))
        self.assertEqual((unavailable["status"], unavailable["updated_at"]), ("unavailable", None))


if __name__ == "__main__":
    unittest.main()
