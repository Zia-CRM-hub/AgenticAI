"""Launcher for the quizassistant:// link used by admin.html's Start button (no web server involved).

    quizassistant://start?backend=claude&quiet=1&watch=1&only=Sample%20Practice%20Quiz

Register the link once with `python install_launcher.py`. Because a browser link is untrusted input, the URL is parsed
into a fixed, validated argument list (never passed through a shell). Reads ANTHROPIC_API_KEY from the environment or
from a `.env` file next to this script (git-ignored).
"""
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import parse_qs, urlparse

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import activity_log as alog  # noqa: E402


def load_env():
    f = HERE / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def build_command(url: str):
    u = urlparse(url)
    if u.scheme != "quizassistant" or u.netloc.strip("/") != "start":
        raise ValueError("unsupported link")
    q = {k: v[0] for k, v in parse_qs(u.query).items()}
    backend = q.get("backend", "claude")
    if backend not in ("claude", "copilot"):
        raise ValueError("bad backend")
    only = q.get("only", "Sample Practice Quiz")
    if not re.fullmatch(r"[\w .\-:()]{1,80}", only):
        raise ValueError("bad window text")
    py = Path(sys.executable)
    pyw = py.with_name("pythonw.exe")
    cmd = [str(pyw if pyw.exists() else py), str(HERE / "quiz_assistant.py"), "--backend", backend]
    if q.get("quiet") == "1":
        cmd.append("--quiet")
    if q.get("watch") == "1":
        cmd.append("--watch")
    if q.get("quiet") == "1" or q.get("watch") == "1":
        cmd += ["--only-window", only]
    return cmd


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: launch_assistant.py quizassistant://start?...")
    cmd = build_command(sys.argv[1])
    hb = alog.read_heartbeat()
    if hb and time.time() - hb["beat"] < 15:
        alog.log("admin", action="start refused", reason="already running")
        return
    load_env()
    alog.LOG_DIR.mkdir(exist_ok=True)
    out = open(alog.LOG_DIR / "assistant_stdout.log", "a", encoding="utf-8")
    flags = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NO_WINDOW", 0)
    subprocess.Popen(cmd, cwd=HERE, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, creationflags=flags)
    alog.log("admin", action="start", cmd=" ".join(cmd[1:]))


if __name__ == "__main__":
    main()
