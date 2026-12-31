"""Token-minimal answering: the screen is read locally (Windows OCR), and only the question + option TEXT is sent to
Claude (no image). The reply is just the answer letter(s); click positions are computed locally from the OCR lines."""
import os
import re

from screen_watch import OPTION

MODEL = os.environ.get("QUIZ_TEXT_MODEL", "claude-haiku-5-5")
TOOL = {"name": "answer", "description": "Report the correct option letter(s).",
        "input_schema": {"type": "object", "properties": {
            "labels": {"type": "array", "items": {"type": "string"}, "description": "Correct option letter(s); several only if the question says select all that apply."},
            "why": {"type": "string", "description": "At most 12 words."},
            "conf": {"type": "number", "description": "0-1"}}, "required": ["labels"]}}


OCR_SCALE = 1.5  # Windows OCR drops very short lines ("A. 2") at 1x; reading at 1.5x recovers them


def read_lines(img):
    """OCR the (active-window) image at 1.5x and return lines in the image's own pixel coordinates."""
    from copilot_backend import ocr_lines
    big = img.resize((int(img.width * OCR_SCALE), int(img.height * OCR_SCALE)))
    return [(txt, x0 / OCR_SCALE, y0 / OCR_SCALE, x1 / OCR_SCALE, y1 / OCR_SCALE) for txt, x0, y0, x1, y1 in ocr_lines(big)]


def question_block(lines):
    """Find a lettered multiple-choice question in OCR lines.
    Returns {"question": str, "options": [(label, text, line)]} or None if the screen shows no question with >=2 options."""
    opts = []
    for l in lines:
        m = OPTION.match(l[0].strip())
        if m:
            opts.append((m.group(1).upper(), l))
    if len({a for a, _ in opts}) < 2:
        return None
    first_y = min(l[2] for _, l in opts)
    stem = " ".join(l[0] for l in lines if first_y - 220 <= l[2] < first_y)
    # option text can sit on the same OCR line ("A. Venus") or on the next one at the same height ("B." then "Mars")
    out = []
    for label, l in opts:
        text = re.sub(OPTION, "", l[0].strip(), count=1).strip()
        if not text:
            same_row = [x[0] for x in lines if x is not l and abs(x[2] - l[2]) < 14 and x[1] > l[1]]
            text = " ".join(same_row)
        out.append((label, text, l))
    # must read like a question, and the options must start at A (rejects tables/menus that merely contain "B." lines)
    looks_like_question = bool(re.search(r"\?|:\s*$|\b(select|choose|which|what|how|who|when|where)\b", stem, re.I))
    if not stem.strip() or not looks_like_question or "A" not in {a for a, _, _ in out}:
        return None
    return {"question": stem, "options": out}


def ask_text(block, offset=(0, 0)):
    """One tiny Claude call (text only). Returns the same dict shape quiz_assistant uses, with click points."""
    import anthropic
    options = "\n".join(f"{a}. {t}" for a, t, _ in block["options"])
    prompt = f"{block['question']}\n{options}\nAnswer with the correct letter(s)."
    msg = anthropic.Anthropic().messages.create(
        model=MODEL, max_tokens=120, tools=[TOOL], tool_choice={"type": "tool", "name": "answer"},
        messages=[{"role": "user", "content": prompt}])
    r = next(b.input for b in msg.content if b.type == "tool_use")
    labels = [x.strip().upper() for x in r.get("labels", []) if x.strip()]
    by = {a: l for a, _, l in block["options"]}
    pts = [{"x": (by[a][1] + by[a][3]) / 2 + offset[0], "y": (by[a][2] + by[a][4]) / 2 + offset[1]} for a in labels if a in by]
    return {"found_question": bool(labels), "question": block["question"],
            "options": [{"label": a, "text": t} for a, t, _ in block["options"]], "answer_labels": labels,
            "explanation": r.get("why", ""), "confidence": r.get("conf"), "click_points": pts, "_scale": 1.0,
            "_located": len(pts) == len(labels) and bool(pts), "_chars_sent": len(prompt)}
