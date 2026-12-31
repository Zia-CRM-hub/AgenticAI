"""Watch mode: notice when a NEW multiple-choice question appears on screen (e.g. after the user submitted and moved
on) and ask for it to be answered. Cheap and local: a tiny screenshot diff gates a Windows OCR pass, and the question
signature (OCR text just above the first option) decides whether it is a question we haven't handled yet."""
import difflib
import re
import time

from PIL import Image, ImageChops

OPTION = re.compile(r"^[\(\[]?([A-H])[\.\):](\s|$)", re.I)  # OCR sometimes lowercases a label ("c. css"); punctuation required: "A.", "B)", "(C:" - not "C O File..."
THUMB = (192, 108)
PIXEL_DELTA = 40        # a pixel counts as changed if its gray level moved by more than this (0-255)
CHANGED_FRACTION = 0.002  # screen "changed" if at least this share of pixels changed (a new question is a few text lines)


def question_signature(lines):
    """Signature of the visible question, or None if the screen doesn't show >=2 lettered options.
    lines: [(text, x0, y0, x1, y1)] from OCR."""
    opts = [(OPTION.match(l[0].strip()), l) for l in lines]
    opts = [(m.group(1).upper(), l) for m, l in opts if m]
    if len({lab for lab, _ in opts}) < 2:
        return None
    first_y = min(l[2] for _, l in opts)
    above = [l[0] for l in lines if first_y - 220 <= l[2] < first_y]  # question text + "Question N of M"
    text = re.sub(r"[×✕✖*]", "x", " ".join(above).lower())  # OCR reads "12 × 8" as "12 x 8" or "128" from run to run
    sig = re.sub(r"[^a-z0-9]", "", text)
    return sig or None


SAME_QUESTION = 0.92  # OCR noise between two reads of one question stays above this; different questions fall below


def same_question(a, b) -> bool:
    return bool(a and b) and difflib.SequenceMatcher(None, a, b).ratio() >= SAME_QUESTION


def _thumb(img: Image.Image):
    return img.convert("L").resize(THUMB)


def changed(a, b) -> bool:
    diff = ImageChops.difference(a, b)
    moved = sum(1 for v in diff.getdata() if v > PIXEL_DELTA)
    return moved / (THUMB[0] * THUMB[1]) >= CHANGED_FRACTION


def watch_loop(*, only_window, grab_fn, title_fn, ocr_fn, enqueue, stop, busy=None, every=2.0, settle=0.8, on_new=None,
               retry=None):
    """Poll until `stop` is set. Calls enqueue() once for every new question signature seen while the focused window
    title contains `only_window`. Never acts on other windows."""
    last_thumb, last_sig = None, None
    while not stop.wait(every):
        if retry is not None and retry.is_set():  # the last attempt on this question failed: look at the screen again
            retry.clear()
            last_sig = last_thumb = None
        if (busy is not None and busy.is_set()) or only_window.lower() not in title_fn().lower():
            last_thumb = None  # re-baseline when we come back to the quiz window
            continue
        img = grab_fn()
        th = _thumb(img)
        if last_thumb is not None and not changed(th, last_thumb):
            continue
        last_thumb = th
        time.sleep(settle)  # let page transitions finish
        img = grab_fn()
        sig = question_signature(ocr_fn(img))
        if sig and not same_question(sig, last_sig):
            last_sig = sig
            if on_new:
                on_new(sig)
            enqueue()
