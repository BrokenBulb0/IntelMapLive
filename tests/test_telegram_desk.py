import json
import tempfile
import unittest
from pathlib import Path
from telegram_desk import INBOX, add_record, publication


def command():
    return {"chat": {"id": -10}, "from": {"id": 27},
            "text": "/publish@DeskBot GLOBAL | Economy | Editorial headline | Original editorial note.",
            "reply_to_message": {"text": "Full original post is deliberately excluded.",
                 "forward_origin": {"type": "channel", "date": 1700000000,
                                    "message_id": 7, "chat": {"username": "GeoPWatch"}}}}


class DeskTests(unittest.TestCase):
    def test_approved_command_publishes_only_editorial_fields(self):
        msg = command()
        record = publication(msg, "-10", "27", "deskbot")
        self.assertEqual(record["url"], "https://t.me/GeoPWatch/7")
        self.assertEqual(record["published_at"], "2023-11-14T22:13:20Z")
        self.assertNotIn("excluded", str(record))
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            first = add_record(record, path)
            record["title"] = "Corrected title"
            second = add_record(record, path)
            self.assertEqual(first["id"], second["id"])
            self.assertEqual(json.loads((path / INBOX).read_text()), [record])

    def test_wrong_author_chat_or_bot_cannot_publish(self):
        for chat, editor, bot in [("-99", "27", "DeskBot"), ("-10", "99", "DeskBot"), ("-10", "27", "OtherBot")]:
            self.assertIsNone(publication(command(), chat, editor, bot))

    def test_unattributed_post_or_unselected_channel_is_rejected(self):
        for origin in [{}, {"type":"channel", "message_id":4, "date":1700000000, "chat":{"username":"Unknown"}}]:
            msg = command()
            msg["reply_to_message"]["forward_origin"] = origin
            with self.assertRaises(ValueError):
                publication(msg, "-10", "27", "deskbot")
