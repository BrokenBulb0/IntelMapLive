"""Publish editor-selected source links from an existing private Telegram group."""

import argparse
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import re
import tempfile
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from newsroom import ROOT, JURISDICTIONS, TOPICS, editorial_story, utc_string, writer_lock

STATE = ROOT / ".intelmap"
INBOX = "telegram-posts.json"
LOG = logging.getLogger("editorial-desk")


def atomic_save(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as out:
        temp = Path(out.name)
        try:
            json.dump(value, out, ensure_ascii=False, indent=2)
            out.write("\n")
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temp.unlink(missing_ok=True)
            raise
    try:
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def add_record(record, directory=STATE):
    item = editorial_story(record)
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = directory / INBOX
    with writer_lock(directory):
        records = json.loads(path.read_text("utf8")) if path.exists() else []
        records = [old for old in records if editorial_story(old)["id"] != item["id"]]
        records.append(record)
        records.sort(key=lambda entry: editorial_story(entry)["published_at"], reverse=True)
        atomic_save(path, records[:100])
    return item


def publication(message, chat_id, editor_id, username):
    if str(message.get("chat", {}).get("id")) != chat_id or str(message.get("from", {}).get("id")) != editor_id:
        return None
    text = message.get("text", "").strip()
    command = re.match(r"^/publish(?:@([\w]+))?(?:\s+|$)", text, flags=re.I)
    if not command or (command[1] and command[1].lower() != username.lower()):
        return None
    origin = message.get("reply_to_message", {}).get("forward_origin", {})
    if origin.get("type") != "channel" or not origin.get("chat", {}).get("username"):
        raise ValueError("Reply to an attributed forward from a selected public channel.")
    fields = [field.strip() for field in text[command.end():].split("|")]
    if len(fields) not in (4, 5):
        raise ValueError("Use /publish REGION | TOPIC | English headline | English summary")
    jurisdiction, topic, title, summary = fields[:4]
    if jurisdiction.upper() not in JURISDICTIONS or topic.title() not in TOPICS:
        raise ValueError("Regions: " + ", ".join(JURISDICTIONS) + ". Topics: " + ", ".join(sorted(TOPICS)))
    record = {
        "kind": "telegram", "title": title, "summary": summary, "language": "en",
        "jurisdiction": jurisdiction.upper(), "topic": topic.title(),
        "url": "https://t.me/{}/{}".format(origin["chat"]["username"], origin["message_id"]),
        "published_at": utc_string(datetime.fromtimestamp(origin["date"], timezone.utc)),
    }
    if len(fields) == 5:
        record["primary_url"] = fields[4]
    editorial_story(record)
    return record


class TelegramError(Exception):
    def __init__(self, code, retry=0):
        super().__init__(f"Telegram API status {code}")
        self.code = code
        self.retry = retry


def call(token, method, params):
    request = Request(f"https://api.telegram.org/bot{token}/{method}",
                      data=json.dumps(params).encode(), headers={"Content-Type": "application/json"})
    try:
        with urlopen(request, timeout=45) as response:
            result = json.load(response)
    except HTTPError as error:
        try:
            retry = int(json.load(error).get("parameters", {}).get("retry_after", 0))
        except (ValueError, TypeError):
            retry = 0
        raise TelegramError(error.code, retry) from None
    if not result.get("ok"):
        raise TelegramError(result.get("error_code", 0))
    return result["result"]


def listen(identify=False):
    token = os.getenv("TELEGRAM_BOT_TOKEN", "")
    if not re.fullmatch(r"[0-9]+:[A-Za-z0-9_-]+", token):
        raise ValueError("Set TELEGRAM_BOT_TOKEN locally.")
    chat = os.getenv("TELEGRAM_EDITOR_CHAT_ID", "")
    editor = os.getenv("TELEGRAM_EDITOR_USER_ID", "")
    if not identify and not (re.fullmatch(r"-\d+", chat) and re.fullmatch(r"\d+", editor)):
        raise ValueError("Set TELEGRAM_EDITOR_CHAT_ID and TELEGRAM_EDITOR_USER_ID to the private group's and editor's numeric IDs.")
    STATE.mkdir(mode=0o700, exist_ok=True)
    checkpoint = STATE / "telegram-offset.json"
    username = call(token, "getMe", {})["username"]
    offset = json.loads(checkpoint.read_text()) if checkpoint.exists() else 0
    LOG.info("Listening for /%s@%s in the editorial group", "deskid" if identify else "publish", username)
    while True:
        try:
            batch = call(token, "getUpdates", {"offset": offset, "timeout": 25, "allowed_updates": ["message"]})
            for update in batch:
                message = update.get("message", {})
                if identify:
                    cmd = message.get("text", "").strip().lower()
                    if cmd == "/deskid@" + username.lower() and message.get("chat", {}).get("type") in ("group", "supergroup"):
                        print("TELEGRAM_EDITOR_CHAT_ID=" + str(message["chat"]["id"]))
                        print("TELEGRAM_EDITOR_USER_ID=" + str(message["from"]["id"]))
                        return
                else:
                    try:
                        record = publication(message, chat, editor, username)
                        if record:
                            published = add_record(record)
                            LOG.info("Saved Telegram clipping to the private inbox: %s", published["id"])
                    except ValueError as err:
                        LOG.warning("Editorial command skipped: %s", err)
                offset = update["update_id"] + 1
                if not identify:
                    atomic_save(checkpoint, offset)
        except TelegramError as error:
            if error.code in (401, 403, 404, 409):
                raise
            LOG.warning("%s; retrying", error)
            time.sleep(max(10, error.retry))
        except (TimeoutError, ConnectionError, OSError) as error:
            # URLs can contain the bot token. Never render raw transport exceptions.
            LOG.warning("Connection or storage error (%s); retrying", type(error).__name__)
            time.sleep(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("listen", help="Poll for an authorized editor's /publish replies")
    commands.add_parser("identify", help="Print IDs when you send /deskid@YourBot in your group")
    import_cmd = commands.add_parser("import", help="Import one reviewed publisher or Telegram record from local JSON")
    import_cmd.add_argument("file", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "import":
            item = add_record(json.loads(args.file.read_text(encoding="utf8")))
            print("Saved to private inbox:" if item["kind"] == "telegram" else "Queued for next feed refresh:", item["id"])
        else:
            listen(args.command == "identify")
    except KeyboardInterrupt:
        return 0
    except (TelegramError, ValueError) as err:
        LOG.error("%s", err)
        return 1
    except OSError as err:
        LOG.error("Connection or storage error (%s)", type(err).__name__)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
