import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from newsroom import SiteHandler

from history_api import BASE, get_response
import history_store


class HistoryApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.db = Path(tmp.name) / "history.sqlite3"
        history_store.ingest(database=cls.db)

    def test_search_and_detail(self):
        code, result = get_response(BASE + "?country=ec&kind=report&limit=1", database=self.db)
        self.assertEqual(code, 200)
        self.assertEqual(len(result["items"]), 1)
        report = result["items"][0]
        self.assertEqual(report["country"], "EC")
        self.assertEqual(report["geography"], "publisher_coverage")
        code, result = get_response(BASE + "/report/" + report["id"], database=self.db)
        self.assertEqual(code, 200)
        self.assertEqual(result["items"][0], report)
        code, result = get_response(BASE + "?kind=earthquake&limit=1", database=self.db)
        self.assertEqual(code, 200)
        self.assertEqual(result["items"][0]["geography"], "event")
        self.assertEqual(get_response(BASE + "/report/missing", database=self.db)[0], 404)

    def test_no_filters_is_a_valid_request(self):
        for url in (BASE, BASE + "?"):
            with self.subTest(url=url):
                code, result = get_response(url, database=self.db)
                self.assertEqual(code, 200)
                self.assertEqual(result["items"], history_store.search(database=self.db))

    def test_read_only_endpoint_serves_json(self):
        client = Mock()
        client.makefile.return_value = io.BytesIO(b"GET /api/v1/history?kind=report&limit=1 HTTP/1.0\r\n\r\n")
        with patch.object(SiteHandler, "log_message"), patch.object(history_store, "DEFAULT_DB", self.db), \
                patch.dict("os.environ", INTELMAP_DATABASE_URL=""):
            SiteHandler(client, ("127.0.0.1", 10000), Mock())
        raw = b"".join(call.args[0] for call in client.sendall.call_args_list)
        headers, body = raw.split(b"\r\n\r\n", 1)
        self.assertIn(b"200 OK", headers)
        self.assertIn(b"application/json", headers)
        self.assertIn(f"Content-Length: {len(body)}".encode(), headers)
        self.assertEqual(json.loads(body)["items"][0]["kind"], "report")

    def test_reject_ambiguous_or_invalid_queries(self):
        for extra in ("?kind=invalid", "?limit=101", "?since=yesterday", "?country=123", "?q=x&q=y",
                      "?unknown", "?q=%00", "?q=%ff", "/report/abc?q=abc", "?database=path"):
            with self.subTest(extra=extra):
                self.assertEqual(get_response(BASE + extra, database=self.db)[0], 400)
        self.assertEqual(get_response("/api/v2/history")[0], 404)
        self.assertEqual(get_response(BASE + "?q=" + "x" * 4096)[0], 414)

    def test_connection_errors_do_not_expose_settings(self):
        with patch("history_store.search", side_effect=RuntimeError("sensitive data")):
            code, result = get_response(BASE)
        self.assertEqual(code, 503)
        self.assertNotIn("sensitive data", str(result))
