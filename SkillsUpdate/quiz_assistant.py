"""Quiz Assistant: a tray-less background helper for PRACTICE / STUDY quizzes.

Press the hotkey -> it screenshots the screen (or a chosen region), asks Claude to read the multiple-choice question,
and shows the suggested answer + a short explanation in a small always-on-top overlay. Optionally it can click the
suggested option (off by default).

Use it for your own practice quizzes, mock exams, flashcards and QA of your own apps. Do NOT use it on graded,
proctored or certification assessments, or anywhere the rules require unaided work.

Run:  python quiz_assistant.py [--select-region] [--auto-click] [--hotkey "<ctrl>+<alt>+q"]
"""
import argparse
import base64
import io
import os
import queue
import sys
import threading
import tkinter as tk
import time

import activity_log as alog

import mss
from PIL import Image

MODEL = os.environ.get("QUIZ_MODEL", "claude-sonnet-5-6")
MAX_EDGE = 1568  # downscale long edge; model coordinates are mapped back to real pixels

TOOL = {
    "name": "report_answer",
    "description": "Report the multiple-choice question visible on screen and the best answer.",
    "input_schema": {
        "type": "object",
        "properties": {
            "found_question": {"type": "boolean", "description": "False if no multiple-choice question is visible."},
            "question": {"type": "string"},
            "options": {"type": "array", "items": {"type": "object", "properties": {
                "label": {"type": "string"}, "text": {"type": "string"}}, "required": ["label", "text"]}},
            "answer_labels": {"type": "array", "items": {"type": "string"},
                              "description": "Label(s) of the correct option(s); several only for select-all questions."},
            "explanation": {"type": "string", "description": "1-3 sentences on why."},
            "confidence": {"type": "number", "description": "0.0-1.0"},
            "click_points": {"type": "array", "description": "Center (x, y) in IMAGE pixels of each chosen option.",
                             "items": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                                       "required": ["x", "y"]}},
        },
        "required": ["found_question"],
    },
}

PROMPT = ("The image is a screenshot of a practice quiz. If it shows a multiple-choice / objective question, read it "
          "and call report_answer with the best answer, a brief explanation, your confidence, and the pixel center of "
          "each chosen option. If the question allows several answers (checkboxes, 'select all that apply'), choose "
          "EVERY correct option: list all their labels in answer_labels and give one click point for each. "
          "If you are unsure, say so in the explanation and lower the confidence. If there is no "
          "question, set found_question=false.")


def grab(region=None):
    """Return (PIL image, left, top) of the region (dict left/top/width/height) or the primary monitor."""
    with mss.mss() as sct:
        box = region or sct.monitors[1]
        shot = sct.grab(box)
        return Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX"), box["left"], box["top"]


def ask_claude(img: Image.Image) -> dict:
    import anthropic
    scale = min(1.0, MAX_EDGE / max(img.size))
    sent = img.resize((int(img.width * scale), int(img.height * scale))) if scale < 1 else img
    buf = io.BytesIO()
    sent.save(buf, format="PNG")
    msg = anthropic.Anthropic().messages.create(
        model=MODEL, max_tokens=1024, tools=[TOOL], tool_choice={"type": "tool", "name": "report_answer"},
        messages=[{"role": "user", "content": [
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": base64.b64encode(buf.getvalue()).decode()}},
            {"type": "text", "text": PROMPT}]}])
    data = next(b.input for b in msg.content if b.type == "tool_use")
    data["_scale"] = scale
    return data


def format_result(d: dict) -> str:
    if not d.get("found_question"):
        return "No multiple-choice question found on screen."
    opts = {o["label"]: o["text"] for o in d.get("options", [])}
    ans = d.get("answer_labels") or []
    shown = ", ".join((a + ". " + opts.get(a, "")).strip() for a in ans) or "?"
    lines = [d.get("explanation", "") if not d.get("answer_labels") else "Answer: " + shown,
             d.get("explanation", "") if d.get("answer_labels") else "",
             f"Confidence: {d['confidence']:.0%}" if d.get("confidence") else ""]
    return "\n".join(l for l in lines if l)


def select_region():
    """Let the user drag a rectangle on a dimmed full-screen overlay. Returns an mss box or None."""
    root = tk.Tk()
    root.attributes("-fullscreen", True, "-topmost", True, "-alpha", 0.3)
    root.configure(bg="black", cursor="crosshair")
    cv = tk.Canvas(root, bg="black", highlightthickness=0)
    cv.pack(fill="both", expand=True)
    st = {}

    def down(e):
        st.update(x0=e.x_root, y0=e.y_root, rect=cv.create_rectangle(e.x, e.y, e.x, e.y, outline="red", width=2))

    def move(e):
        if "rect" in st:
            cv.coords(st["rect"], st["x0"] - root.winfo_rootx(), st["y0"] - root.winfo_rooty(), e.x, e.y)

    def up(e):
        st.update(x1=e.x_root, y1=e.y_root)
        root.destroy()

    cv.bind("<ButtonPress-1>", down), cv.bind("<B1-Motion>", move), cv.bind("<ButtonRelease-1>", up)
    root.bind("<Escape>", lambda e: root.destroy())
    root.mainloop()
    if "x1" not in st:
        return None
    l, t = min(st["x0"], st["x1"]), min(st["y0"], st["y1"])
    w, h = abs(st["x1"] - st["x0"]), abs(st["y1"] - st["y0"])
    return {"left": l, "top": t, "width": w, "height": h} if w > 20 and h > 20 else None


def foreground_title() -> str:
    """Title of the window that currently has focus (Windows)."""
    import ctypes
    u = ctypes.windll.user32
    h = u.GetForegroundWindow()
    buf = ctypes.create_unicode_buffer(512)
    u.GetWindowTextW(h, buf, 512)
    return buf.value


def active_window_box():
    """Screen box (mss format) of the focused window, so only the active window is read; None -> full screen."""
    import ctypes
    from ctypes import wintypes
    u = ctypes.windll.user32
    r = wintypes.RECT()
    if not u.GetWindowRect(u.GetForegroundWindow(), ctypes.byref(r)):
        return None
    with mss.mss() as sct:
        m = sct.monitors[0]
    l, t = max(r.left, m["left"]), max(r.top, m["top"])
    w, h = min(r.right, m["left"] + m["width"]) - l, min(r.bottom, m["top"] + m["height"]) - t
    return {"left": l, "top": t, "width": w, "height": h} if w > 200 and h > 200 else None


class Overlay:
    """Small always-on-top, click-through-safe result window; hidden until a result arrives."""

    def __init__(self, root: tk.Tk):
        self.root = root
        root.withdraw()
        root.overrideredirect(False)
        root.title("Quiz Assistant")
        root.attributes("-topmost", True)
        self.label = tk.Label(root, text="", justify="left", wraplength=420, font=("Segoe UI", 11), padx=12, pady=10,
                              bg="#1e1e2e", fg="#cdd6f4")
        self.label.pack()
        root.protocol("WM_DELETE_WINDOW", root.withdraw)
        root.bind("<Escape>", lambda e: root.withdraw())

    def show(self, text: str):
        self.label.config(text=text)
        self.root.update_idletasks()
        w, h = self.root.winfo_reqwidth(), self.root.winfo_reqheight()
        self.root.geometry(f"+{self.root.winfo_screenwidth() - w - 24}+{self.root.winfo_screenheight() - h - 72}")
        self.root.deiconify()
        self.root.lift()


def main():
    for stream in (sys.stdout, sys.stderr):  # window titles can contain characters the Windows console codec rejects
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hotkey", default="<ctrl>+<alt>+q", help="capture hotkey (pynput syntax)")
    ap.add_argument("--select-region", action="store_true", help="drag a region to watch instead of the full screen")
    ap.add_argument("--backend", choices=["claude", "copilot"], default="claude",
                    help="claude = Anthropic API (needs ANTHROPIC_API_KEY); copilot = drive the Microsoft Copilot desktop app")
    ap.add_argument("--auto-click", action="store_true", help="also click the suggested option (off by default)")
    ap.add_argument("--quiet", action="store_true",
                    help="no overlay, no region box, never changes windows: capture -> ask Claude -> select the answer "
                         "option (not Submit). Implies --auto-click. With --backend copilot it works through Copilot's "
                         "UI Automation tree (OCR text only, Copilot window stays where it is). Only acts while the focused "
                         "window title contains --only-window.")
    ap.add_argument("--watch", action="store_true",
                    help="also answer each NEW question automatically (e.g. after you submit and move to the next one). "
                         "Implies --auto-click; needs the Claude backend. Acts only while the focused window title "
                         "contains --only-window. Combine with --quiet for no overlay.")
    ap.add_argument("--image", action="store_true",
                    help="send the screenshot image to Claude instead of OCR text (more tokens; only for pages "
                         "Windows OCR cannot read)")
    ap.add_argument("--only-window", default="Sample Practice Quiz",
                    help="quiet mode acts only if the focused window title contains this text (default: the sample quiz)")
    args = ap.parse_args()
    if args.quiet:
        args.auto_click, args.select_region = True, False
    if args.watch:
        args.auto_click = True
        if args.backend != "claude":
            sys.exit("--watch needs --backend claude (the Copilot backend cannot answer in the background).")
    guarded = args.quiet or args.watch  # only act on the allowed window

    if args.backend == "claude" and not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit("Set ANTHROPIC_API_KEY first (or use --backend copilot).")
    if args.backend == "copilot" and args.auto_click and not args.quiet:
        sys.exit("--auto-click with Copilot needs --quiet (background mode locates the option by OCR).")
    if args.backend == "copilot":
        if args.quiet:
            from copilot_backend import ask_copilot_background as ask
        else:
            from copilot_backend import ask_copilot as ask
    else:
        ask = ask_claude

    region = select_region() if args.select_region else None
    if args.select_region and not region:
        sys.exit("No region selected.")

    from pynput import keyboard
    jobs: "queue.Queue[str]" = queue.Queue()
    busy = threading.Event()

    def trigger():
        if not busy.is_set():
            jobs.put("hotkey")

    listener = keyboard.GlobalHotKeys({args.hotkey: trigger})
    listener.start()
    alog.log("started", backend=args.backend, quiet=args.quiet, watch=args.watch, auto_click=args.auto_click,
             only_window=args.only_window if guarded else None, hotkey=args.hotkey)
    hb_info = {"backend": args.backend, "quiet": args.quiet, "watch": args.watch, "auto_click": args.auto_click,
               "hotkey": args.hotkey, "paused": False}
    alog.start_heartbeat(hb_info)
    seen = (alog.read_control() or {}).get("id")  # ignore any command left over from before we started
    state = {"stop_reason": "exit", "last_check": 0.0}

    root = tk.Tk()
    ov = Overlay(root)
    if args.quiet:
        ov.show = lambda text: print(text, flush=True)  # nothing on screen: results go to the terminal only
        ov.root.withdraw = lambda: None
        print(f"Quiet mode: press {args.hotkey} while a window titled '*{args.only_window}*' is focused.", flush=True)
    else:
        ov.show(f"Quiz Assistant running.\nPress {args.hotkey} to analyse the screen.\nEsc closes this box; Ctrl+C in the terminal quits.")

    def work(source="hotkey"):
        busy.set()
        t0 = time.time()
        alog.log("triggered", window=foreground_title(), source=source)
        try:
            if guarded and args.only_window.lower() not in foreground_title().lower():
                print(f"Ignored: focused window is '{foreground_title()}', not '*{args.only_window}*'.", flush=True)
                alog.log("ignored", reason="window title mismatch", window=foreground_title())
                return
            if not args.quiet:
                root.after(0, ov.root.withdraw)  # keep the overlay out of the screenshot
                threading.Event().wait(0.25)
            text_mode = args.backend == "claude" and not args.image
            box = region or (active_window_box() if guarded else None)   # only the active window is read
            img, left, top = grab(box)
            if text_mode:  # local gate: no question on screen -> no API call, no tokens
                from text_answer import question_block, read_lines
                block = question_block(read_lines(img))
                if block is None:
                    alog.log("skipped", reason="no question on screen", source=source)
                    print("No question on screen - nothing sent.", flush=True)
                    if source == "watch" and fails["n"] < 3:
                        fails["n"] += 1
                        retry_watch.set()
                    return
            root.after(0, lambda: ov.show("Thinking..." if args.backend == "claude" else
                                          "Asking Copilot... (don't touch the mouse/keyboard until the answer appears)"))
            if text_mode:
                from text_answer import ask_text
                d = ask_text(block)   # click points are window-relative; the click code adds left/top
            else:
                d = ask(img)
            alog.log("answer", backend=args.backend, source=source, found=bool(d.get("found_question")),
                     question=d.get("question"), options=d.get("options") or [],
                     labels=d.get("answer_labels") or [], explanation=d.get("explanation"),
                     confidence=d.get("confidence"), located=d.get("_located"),
                     latency_ms=int((time.time() - t0) * 1000), mode="text" if text_mode else "image",
                     chars_sent=d.get("_chars_sent"))
            text = format_result(d)
            root.after(0, lambda: ov.show(text))
            if source == "watch":
                if d.get("found_question"):
                    fails["n"] = 0
                elif fails["n"] < 3:
                    fails["n"] += 1
                    retry_watch.set()
            if (args.auto_click and d.get("found_question") and d.get("click_points")
                    and (d.get("confidence", 0) >= 0.7 or d.get("_located"))):
                import pyautogui
                for p in d["click_points"]:
                    pyautogui.click(left + p["x"] / d["_scale"], top + p["y"] / d["_scale"])
                alog.log("click", count=len(d["click_points"]), labels=d.get("answer_labels") or [])
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {e}"[:300]  # `e` is unbound once the except block ends, so copy it for the lambda
            alog.log("error", error=err, latency_ms=int((time.time() - t0) * 1000))
            if source == "watch" and fails["n"] < 3:
                fails["n"] += 1
                retry_watch.set()
            root.after(0, lambda: ov.show(f"Error: {err}"))
        finally:
            busy.clear()

    def check_control():
        """Commands from admin.html: stop / pause / resume (written to logs/control.json)."""
        nonlocal seen
        c = alog.read_control()
        if not c or c.get("id") == seen:
            return
        seen = c.get("id")
        cmd = c.get("cmd")
        alog.log("control", cmd=cmd)
        if cmd == "stop":
            state["stop_reason"] = "admin"
            root.quit()
        elif cmd in ("pause", "resume"):
            hb_info["paused"] = cmd == "pause"
            print("Paused." if hb_info["paused"] else "Resumed.", flush=True)

    def poll():
        if time.time() - state["last_check"] > 2:
            state["last_check"] = time.time()
            check_control()
        try:
            src = jobs.get_nowait()
            if hb_info["paused"]:
                alog.log("ignored", reason="paused", source=src)
            else:
                threading.Thread(target=work, args=(src,), daemon=True).start()
        except queue.Empty:
            pass
        root.after(150, poll)

    stop_watch = threading.Event()
    retry_watch = threading.Event()
    fails = {"n": 0}
    if args.watch:
        from screen_watch import watch_loop
        from text_answer import read_lines as ocr_lines
        threading.Thread(target=watch_loop, daemon=True, kwargs=dict(
            only_window=args.only_window, grab_fn=lambda: grab(region)[0], title_fn=foreground_title, ocr_fn=ocr_lines,
            enqueue=lambda: jobs.put("watch"), stop=stop_watch, busy=busy, retry=retry_watch)).start()
        print(f"Watch mode: new questions in a window titled '*{args.only_window}*' are answered automatically.",
              flush=True)

    poll()
    try:
        root.mainloop()
    finally:
        stop_watch.set()
        listener.stop()
        alog.log("stopped", reason=state["stop_reason"])
        alog.clear_heartbeat()


if __name__ == "__main__":
    main()
