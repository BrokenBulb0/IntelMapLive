"""Read-only history endpoints shared by local and container deployments."""

import re
from urllib.parse import parse_qs, urlsplit

import history_store

BASE = "/api/v1/history"
DETAIL = re.compile(BASE + r"/([a-z]+)/([A-Za-z0-9_-]{1,256})")


def get_response(target, *, database=None):
    if len(target) > 4096:
        return 414, {"error": "Request too long"}
    try:
        path, query = urlsplit(target)[2:4]
        detail = DETAIL.fullmatch(path)
        if path != BASE and not detail:
            return 404, {"error": "Unknown endpoint"}
        keys = {"limit"} if detail else {"limit", "country", "kind", "since", "q"}
        # Python 3.10's strict query parser treats an empty query as a malformed field.
        fields = {}
        if query:
            fields = parse_qs(query, max_num_fields=len(keys), keep_blank_values=True,
                              strict_parsing=True, errors="strict")
        if fields.keys() - keys or any(len(values) != 1 for values in fields.values()):
            raise ValueError
        params = {key: values[0] for key, values in fields.items()}
        limit = params.pop("limit", "50")
        if not re.fullmatch(r"[1-9][0-9]?|100", limit):
            raise ValueError
        if detail:
            rows = history_store.timeline(*detail.groups(), limit=int(limit), database=database)
            if not rows:
                return 404, {"error": "Record not found"}
        else:
            rows = history_store.search(query=params.pop("q", ""), limit=int(limit),
                                        database=database, **params)
        return 200, {"version": 1, "items": rows}
    except (ValueError, OverflowError):
        return 400, {"error": "Invalid history parameters"}
    except Exception:
        # No driver exceptions, database URLs or filesystem paths in HTTP errors.
        return 503, {"error": "History temporarily unavailable"}
