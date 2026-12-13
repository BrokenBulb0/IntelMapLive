import copy
import unittest

from story_groups import group_reports


def report(uid, title="Quito approves new funding for public transit", **fields):
    return {"id": uid, "source_id": "paper-" + uid, "url": f"https://{uid}.example/news",
            "title": title, "language": "en", "kind": "publisher", "country_code": "EC",
            "published_at": "2026-12-13T09:00:00Z", "time_basis": "published", **fields}


class StoryGroupTests(unittest.TestCase):
    def test_syndication_preserves_provenance_and_timeline(self):
        first = report("a", first_seen_at="2026-12-14T10:00:00Z", license="Source terms")
        second = report("b", "Breaking news: Quito approves new funding for public transit!",
                        published_at="2026-12-13T11:00:00Z", media=[{"credit": "Photo desk"}])
        latest = report("c", "QUITO APPROVES NEW FUNDING FOR PUBLIC TRANSIT.",
                        published_at="2026-12-13T12:00:00Z", time_basis="source_updated")
        items = [second, latest, first]
        original = copy.deepcopy(items)
        lead, = group_reports(items)
        self.assertEqual(items, original)
        self.assertEqual(lead, {**latest, "coverage": [second, first],
                                "coverage_updated_at": latest["published_at"],
                                "group_method": "headline_similarity"})
        self.assertEqual(group_reports(reversed(items)), [lead])
        self.assertEqual(group_reports([lead]), [lead])

    def test_manual_primary_survives_older_date_and_nested_coverage(self):
        primary = report("a")
        extra = report("b", "A second story", primary_url=primary["url"], published_at="2026-12-13T10:00:00Z")
        last = report("c", "An interview", primary_url=primary["url"], published_at="2026-12-13T11:00:00Z")
        linked = {**primary, "coverage": [{**extra, "coverage": [last]}]}
        another = report("d")
        orphan = report("e", primary_url="https://another.example/story")
        grouped = group_reports([linked, another, orphan])
        self.assertCountEqual(grouped, [{**primary, "coverage": [last, extra],
                                        "coverage_updated_at": last["published_at"]}, another, orphan])

    def test_only_original_headlines_match(self):
        title = "Quito aprueba nuevos fondos para el transporte público"
        translated = report("a", translated=True, original_language="es", original_title=title)
        original = report("b", "Última hora: " + title, language="es")
        different = report("c", translated=True, original_language="es", original_title=title.replace("Quito", "Loja"))
        english = report("d")
        incomplete = report("e", translated=True)
        grouped = group_reports([translated, original, different, english, incomplete])
        self.assertEqual(len(grouped), 4)
        lead, = (item for item in grouped if "coverage" in item)
        self.assertEqual(lead["id"], "b")
        self.assertEqual(lead["coverage"], [translated])

    def test_no_cross_country_statement_archive_or_missing_scope_matches(self):
        for fields in ({"kind": "official"}, {"country_code": "PE"}, {"country_code": None},
                       {"archive": True}, {"report_type": "statement"}, {"time_basis": "statement_date"},
                       {"time_precision": "day"}, {"kind": "telegram"}, {"published_at": "unknown"},
                       {"published_at": "2026-12-13"}):
            with self.subTest(fields=fields):
                self.assertEqual(len(group_reports([report("a"), report("b", **fields)])), 2)
        for fields in ({"report_type": "statement"}, {"archive": True}, {"country_code": None}):
            with self.subTest(both=fields):
                self.assertEqual(len(group_reports([report("a", **fields), report("b", **fields)])), 2)

    def test_near_matches_with_material_differences_stay_separate(self):
        pairs = [
            ("INEC publica las cifras de inflación de julio 2026",
             "INEC publica las cifras de inflación de junio 2026"),
            ("Quito mayor backs council in transit vote", "Quito council backs mayor in transit vote"),
            ("Quito will approve new funding for transit", "Quito will not approve new funding for transit"),
            ("Quito approves $1.5 million for new rail line", "Quito approves $15 million for new rail line"),
            ("Quito approves $15 million for new rail line", "Quito approves €15 million for new rail line"),
            ("Quito reports growth of +2% in rail traffic", "Quito reports growth of -2% in rail traffic"),
            ("Election news", "Election news"),
        ]
        for left, right in pairs:
            with self.subTest(right=right):
                self.assertEqual(len(group_reports([report("a", left), report("b", right)])), 2)

    def test_recurring_releases_cannot_chain_across_days(self):
        title = "Federal Reserve issues FOMC statement"
        rows = [report(str(i), title, kind="official", country_code="US", published_at=date)
                for i, date in enumerate(("2026-12-11T20:00:00Z", "2026-12-12T16:00:00Z",
                                          "2026-12-13T09:00:00Z", "2026-11-05T09:00:00Z"))]
        grouped = group_reports(rows)
        self.assertEqual(len(grouped), 3)
        self.assertEqual(grouped[0]["coverage"], [rows[1]])
        self.assertCountEqual(grouped[1:], [rows[0], rows[3]])


if __name__ == "__main__":
    unittest.main()
