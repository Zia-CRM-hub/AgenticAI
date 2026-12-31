"""Shared event log + heartbeat used by quiz_assistant.py (writer) and admin_server.py (reader).

Files live in ./logs next to this module (the admin.html page reads them through the browser's folder access):
  events.jsonl    one JSON object per line: {"ts": epoch_seconds, "kind": "...", ...}
  control.json    command written by admin.html (stop / pause / resume); the assistant polls it
  heartbeat.json  rewritten every few seconds by a running assistant: pid, started_at, backend, ...
Only metadata is logged (labels, timings, window title). Screen text and screenshots are never written here.
"""
import json
import os
import threading
import time
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"
EVENTS = LOG_DIR / "events.jsonl"
HEARTBEAT = LOG_DIR / "heartbeat.json"
CONTROL = LOG_DIR / "control.json"
HEARTBEAT_EVERY_S = 5
_lock = threading.Lock()


def log(kind: str, **data):
    LOG_DIR.mkdir(exist_ok=True)
    rec = {"ts": round(time.time(), 3), "kind": kind, "pid": os.getpid(), **data}
    with _lock, open(EVENTS, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, default=str) + "\n")


def read_events(limit: int = 0):
    if not EVENTS.exists():
        return []
    out = []
    with open(EVENTS, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except ValueError:
                pass
    return out[-limit:] if limit else out


def read_control():
    """Latest command written by the admin page: {"cmd": "stop"|"pause"|"resume", "id": "...", "ts": ...} or None."""
    try:
        return json.loads(CONTROL.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def start_heartbeat(info: dict):
    """Background thread that keeps heartbeat.json fresh while the assistant process is alive."""
    started = time.time()

    def beat():
        while True:
            try:
                LOG_DIR.mkdir(exist_ok=True)
                tmp = HEARTBEAT.with_suffix(".tmp")
                tmp.write_text(json.dumps({"pid": os.getpid(), "started_at": started, "beat": time.time(), **info}),
                               encoding="utf-8")
                os.replace(tmp, HEARTBEAT)
            except OSError:
                pass
            time.sleep(HEARTBEAT_EVERY_S)

    threading.Thread(target=beat, daemon=True).start()


def clear_heartbeat():
    try:
        HEARTBEAT.unlink()
    except OSError:
        pass


def read_heartbeat():
    try:
        return json.loads(HEARTBEAT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
