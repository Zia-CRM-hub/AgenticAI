"""Backend that asks the Microsoft Copilot desktop app (Windows) via UI automation.

Copilot has no public API, so this drives its window like a user would: focus the window, paste the screenshot from the
clipboard, paste a short prompt, press Enter, wait until the reply stops changing, then select-all + copy the page and
parse the last 'ANSWER[tag]:' line. It is slower and more fragile than an API (UI layout changes can break it), and it
cannot return click coordinates, so --auto-click is not available with this backend.
"""
import os
import re
import subprocess
import time
import uuid

import pyautogui
import pyperclip
from PIL import Image

WINDOW_TITLE_RE = r".*Copilot.*"
REPLY_TIMEOUT_S = 90

def build_prompt(tag: str) -> str:
    return ("This screenshot is from a practice quiz. Reply in EXACTLY this format and nothing else:\n"
            f"ANSWER[{tag}]: <option letter(s)>\nWHY: <one short sentence>\n"
            "If the screenshot shows no multiple-choice question, use the letter Z as the answer.")


def _reply_hits(text: str, tag: str):
    """(answer, why) pairs from the copied page, ignoring the template line that is part of our own prompt."""
    hits = re.findall(rf"ANSWER\[{tag}\]:\s*([^\r\n]+)(?:\r?\n+\s*WHY:\s*([^\r\n]*))?", text, flags=re.I)
    return [(a.strip(), (w or "").strip()) for a, w in hits if not a.strip().startswith("<")]


_PS_SET_IMAGE = ("Add-Type -AssemblyName System.Windows.Forms,System.Drawing;"
                 "$i=[System.Drawing.Image]::FromFile('{path}');[System.Windows.Forms.Clipboard]::SetImage($i);$i.Dispose()")


def _image_to_clipboard(img: Image.Image, tmp_path: str):
    tmp_path = os.path.abspath(tmp_path)
    img.save(tmp_path, format="PNG")
    r = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", _PS_SET_IMAGE.format(path=tmp_path)],
                       capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError("could not put the screenshot on the clipboard: " + r.stderr.strip()[:200])


def _focus_copilot():
    """Bring the Copilot window to the front and VERIFY it has focus (Windows may refuse a background focus steal)."""
    import ctypes
    from pywinauto import Desktop
    win = Desktop(backend="uia").window(title_re=WINDOW_TITLE_RE, visible_only=True)
    win.wait("exists", timeout=5)
    user32 = ctypes.windll.user32
    for attempt in range(5):
        if win.get_show_state() == 2:  # minimized
            win.restore()
        pyautogui.press("alt")  # tapping Alt lifts Windows' foreground-lock so SetForegroundWindow is honoured
        user32.SetForegroundWindow(win.handle)
        try:
            win.set_focus()
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
        if user32.GetForegroundWindow() == win.handle:
            return win.rectangle()
    raise RuntimeError("could not bring the Copilot window to the front; refusing to type into another window")


def _read_page() -> str:
    pyperclip.copy("")
    pyautogui.hotkey("ctrl", "a")
    pyautogui.hotkey("ctrl", "c")
    time.sleep(0.3)
    return pyperclip.paste()


def _parse(text: str, tag: str) -> dict:
    hits = _reply_hits(text, tag)
    if not hits:
        return {"found_question": False, "explanation": "No reply from Copilot (timed out or UI changed).",
                "_raw": text[-300:]}
    ans, why = hits[-1]
    labels = re.findall(r"\b([A-H])\b", ans.upper())
    if not labels or "Z" in ans.upper():
        return {"found_question": False}
    return {"found_question": True, "answer_labels": labels, "explanation": why, "confidence": 0.0, "options": []}


def ask_copilot(img: Image.Image, tmp_path: str = "_shot.png") -> dict:
    tag = uuid.uuid4().hex[:5]
    rect = _focus_copilot()
    # click the message box near the bottom of the window to make sure it has focus
    pyautogui.click((rect.left + rect.right) // 2, rect.bottom - 60)
    time.sleep(0.3)
    _image_to_clipboard(img, tmp_path)
    pyautogui.hotkey("ctrl", "v")
    time.sleep(2.0)  # let the attachment upload/thumbnail appear
    pyperclip.copy(build_prompt(tag))
    pyautogui.hotkey("ctrl", "v")
    time.sleep(0.4)
    pyautogui.press("enter")

    # wait for the reply: copy the page repeatedly until a new ANSWER line exists and the text is stable
    deadline, last, stable = time.time() + REPLY_TIMEOUT_S, "", 0
    time.sleep(4)
    while time.time() < deadline:
        pyautogui.click((rect.left + rect.right) // 2, (rect.top + rect.bottom) // 2)  # focus the page, not the box
        text = _read_page()
        if _reply_hits(text, tag) and text == last:
            stable += 1
            if stable >= 2:
                break
        else:
            stable = 0
        last = text
        time.sleep(2)
    return _parse(last, tag)


# --------------------------------------------------------------------------------------------------------------------
# Background mode: never brings Copilot (or anything) to the front and never touches the clipboard.
#   screenshot --Windows OCR--> text + line positions --UI Automation--> Copilot's "Message Copilot" box + Send button
#   --> read the reply from Copilot's UI tree --> map the answer letter back to the OCR line to get a click point.
# Images can't be attached without focus, so only the OCR text is sent to Copilot.
# --------------------------------------------------------------------------------------------------------------------
def ocr_lines(img: Image.Image):
    """[(text, x0, y0, x1, y1)] for each OCR line, in image pixels, top to bottom."""
    import asyncio
    import winocr
    res = asyncio.run(winocr.recognize_pil(img, "en"))
    out = []
    for ln in res.lines:
        ws = list(ln.words)
        if not ws:
            continue
        x0 = min(w.bounding_rect.x for w in ws)
        y0 = min(w.bounding_rect.y for w in ws)
        x1 = max(w.bounding_rect.x + w.bounding_rect.width for w in ws)
        y1 = max(w.bounding_rect.y + w.bounding_rect.height for w in ws)
        out.append((ln.text, x0, y0, x1, y1))
    return sorted(out, key=lambda l: (round(l[2] / 8), l[1]))


def build_text_prompt(tag: str, screen_text: str) -> str:
    return ("Below is OCR text of a practice quiz screen. If it contains a multiple-choice question, reply in EXACTLY "
            f"this format and nothing else:\nANSWER[{tag}]: <option letter(s)>\nWHY: <one short sentence>\n"
            "If there is no multiple-choice question, use the letter Z as the answer.\n\nSCREEN TEXT:\n" + screen_text)


def _copilot_window():
    from pywinauto import Desktop
    win = Desktop(backend="uia").window(title_re=WINDOW_TITLE_RE, visible_only=False)
    win.wait("exists", timeout=5)
    return win


def _find(win, control_type, name=None, name_re=None):
    for e in win.descendants(control_type=control_type):
        n = e.element_info.name or ""
        if (name is not None and n == name) or (name_re and re.match(name_re, n)):
            return e
    return None


def _page_text(win) -> str:
    parts = []
    for e in win.descendants():
        n = e.element_info.name
        if n and len(n) > 3:
            parts.append(n)
    return "\n".join(parts)


def ask_copilot_background(img: Image.Image) -> dict:
    tag = uuid.uuid4().hex[:5]
    lines = ocr_lines(img)
    screen_text = "\n".join(l[0] for l in lines)
    if len(screen_text.strip()) < 15:
        return {"found_question": False, "explanation": "OCR found no text on screen."}

    win = _copilot_window()
    for _ in range(5):  # clear any attachment left in the message box so only our text is sent
        rm = _find(win, "Button", name_re=r"^Remove ")
        if not rm:
            break
        rm.invoke()
        time.sleep(0.3)
    box = _find(win, "Edit", name="Message Copilot")
    if box is None:
        raise RuntimeError("Copilot's 'Message Copilot' box was not found through UI Automation")
    prompt = build_text_prompt(tag, screen_text)
    box.iface_value.SetValue(prompt)
    time.sleep(0.6)
    if prompt[:30] not in (box.iface_value.CurrentValue or ""):
        raise RuntimeError("Copilot's message box ignores text set through UI Automation (it is a rich-text editor), so "
                           "background mode cannot type into it. Use --backend claude for quiet mode, or the "
                           "focus-based Copilot mode without --quiet.")
    send = _find(win, "Button", name="Send")
    if send is None:
        raise RuntimeError("Copilot's Send button was not found")
    send.invoke()

    deadline, last, stable, hits = time.time() + REPLY_TIMEOUT_S, "", 0, []
    while time.time() < deadline:
        time.sleep(2.5)
        text = _page_text(win)
        hits = _reply_hits(text, tag)
        if hits and text == last:
            stable += 1
            if stable >= 2:
                break
        else:
            stable = 0
        last = text
    d = _parse(last, tag)
    if not d.get("found_question"):
        return d
    points = []
    for label in d["answer_labels"]:
        pat = re.compile(rf"^[\(\[]?{label}[\.\):](\s|$)", re.I)  # punctuation required, so "C O File..." is not option C
        m = next((l for l in lines if pat.match(l[0].strip())), None)
        if m:
            points.append({"x": (m[1] + m[3]) / 2, "y": (m[2] + m[4]) / 2})
    d["click_points"] = points
    d["_located"] = bool(points)  # Copilot gives no confidence score; this only says the option was found on screen
    d["_scale"] = 1.0
    return d
