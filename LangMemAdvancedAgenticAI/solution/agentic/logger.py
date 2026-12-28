"""Structured, searchable logging: one JSON object per line in logs/events.jsonl."""
import json
from datetime import datetime
from typing import Any, Dict, List

from agentic.config import LOG_FILE


def log_event(event: str, ticket_id: Any = None, thread_id: str = None, agent: str = None, **data) -> None:
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    rec = {"ts": datetime.now().isoformat(timespec="milliseconds"), "event": event, "ticket_id": ticket_id,
           "thread_id": thread_id, "agent": agent, "data": data}
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def search_logs(**filters) -> List[Dict]:
    """Filter events by top-level fields, e.g. search_logs(event='routing', ticket_id=3)."""
    if not LOG_FILE.exists():
        return []
    out = []
    for line in LOG_FILE.read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        if all(rec.get(k) == v for k, v in filters.items()):
            out.append(rec)
    return out
