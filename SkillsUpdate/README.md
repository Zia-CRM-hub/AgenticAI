# Quiz Assistant (SkillsUpdate)

A small background helper for **practice and study quizzes**. Press a hotkey and it screenshots the screen, has Claude
read the multiple-choice question, and shows the suggested answer with a short explanation in an overlay.

> Intended for your own practice quizzes, mock exams, flashcards and QA of apps you own. Do not use it on graded,
> proctored or certification assessments, or anywhere the rules require unaided work.

## Setup (Windows)
```
pip install -r requirements.txt
set ANTHROPIC_API_KEY=sk-ant-...
python quiz_assistant.py
```

## Try it on the sample quiz
Open [sample_quiz.html](sample_quiz.html) in a browser (double-click it), start `quiz_assistant.py`, and press the
hotkey. It is a 5-question practice quiz (A-D options, Submit/Next, score at the end), so you can see the suggested
answer in the overlay and test `--auto-click` safely.

## Using the Microsoft Copilot app instead of the API
```
python quiz_assistant.py --backend copilot
```
No API key needed. It drives the Copilot desktop app's window: focuses it, pastes the screenshot, sends a short prompt,
waits for the reply and reads it back by select-all + copy (`copilot_backend.py`). While it works (about 10-30 s)
do not touch the mouse or keyboard, because it is sending real keystrokes and clicks to whatever has focus.
Limits: it is slower and more fragile than the API (a Copilot UI update can break it), shows no confidence score,
and `--auto-click` is not available because Copilot cannot return click coordinates.

## Quiet mode (keeps the quiz window in front, nothing on screen)
```
set ANTHROPIC_API_KEY=sk-ant-...
python quiz_assistant.py --quiet
```
With the quiz page focused, press the hotkey: it captures the screen, asks Claude, and selects the answer option
(it never presses Submit). No overlay and no region box are shown, and no window is switched; status goes to the
terminal. It only acts while the focused window's title contains `--only-window` (default `Sample Practice Quiz`), so it
cannot silently answer other pages.

**Copilot in quiet mode does not work.** `--quiet --backend copilot` is wired up (OCR text -> Copilot's UI Automation tree ->
click by OCR position), but Copilot's message box is a rich-text editor that ignores text set through UI Automation, so it
cannot be typed into without focus (tested 2026-12-31). The app stops with an explanatory error. Use `--backend claude` for
quiet mode. The OCR -> locate option -> click half works (verified on the sample quiz).

## Admin page (static React page, no web server)
Open **[admin.html](admin.html)** directly in Edge or Chrome (double-click). Add `?demo` to the address to preview it with
sample data. It needs internet access once per load for React (CDN).

1. Click **Choose folder** and pick this `SkillsUpdate` folder (remembered afterwards; the browser may ask to reconnect).
2. **Status:** Running / Paused / Stopped, uptime, heartbeat, pid, backend, last started/stopped.
3. **Stop / Pause / Resume:** the page writes `logs/control.json`; the running assistant checks it every ~2 s.
4. **Start:** opens a `quizassistant://start?...` link handled by `launch_assistant.py`. Register it once (current user, no
   admin) with `python install_launcher.py` (`--uninstall` removes it). Without that, the page shows the command to run.
   Put `ANTHROPIC_API_KEY=...` in a git-ignored `.env` file here so the launcher can pass it on.
5. **Analytics**, **Questions & answers** (question, options, chosen answer, explanation, confidence, hotkey/auto source)
   and **Logs** (filterable, Clear button) are read from `logs/events.jsonl`.

The assistant records questions and answers (as extracted by Claude) in `logs/events.jsonl` on your machine; screenshots
are never saved. The launcher validates the link into a fixed argument list (backend must be claude/copilot, window text
limited to plain characters), so a web page cannot make it run arbitrary commands.

### Auto-answer the next question (`--watch`)
`python quiz_assistant.py --quiet --watch` also answers each *new* question automatically: after you submit and move on,
it notices the new question (cheap screenshot diff + local OCR), asks Claude, and selects the option (never Submit).
It only acts while the focused window title contains `--only-window`. Claude backend only.

## What it does (and doesn't) in quiet / watch mode
- Reads only the **active window**, locally (Windows OCR at 1.5x). If no question with lettered options is visible,
  nothing is sent anywhere. Otherwise it sends only the question + option **text** to Claude (small model, 120-token cap).
- **Never changes focus or windows, and never presses Submit / Next** - it only selects the option(s) (radio buttons or
  checkboxes, several for select-all questions). You press Submit and Next; the next question is then answered.
- Known limit: Windows OCR can drop very short option lines on some screens; use `--image` for those pages.

## Usage
| Flag | Meaning |
|---|---|
| `--hotkey "<ctrl>+<alt>+q"` | capture hotkey (default shown) |
| `--select-region` | drag a rectangle at start so only the quiz area is sent |
| `--backend claude\|copilot` | `claude` (default, Anthropic API) or `copilot` (Microsoft Copilot desktop app) |
| `--quiet` / `--only-window TEXT` | silent mode described above |
| `--image` | send the screenshot instead of OCR text (more tokens) |
| `--watch` | auto-answer each new question (implies `--auto-click`, Claude backend) |
| `--auto-click` | also click the suggested option(s); off by default, only when confidence >= 70% |

Set `QUIZ_MODEL` to use a different Claude model (default `claude-sonnet-5-6`).

## How it works
1. `pynput` listens for the global hotkey while the Tk overlay runs on the main thread.
2. `mss` grabs the screen/region (the overlay hides first so it isn't captured), downscaled to 1568px.
3. Claude gets the image and is forced to call a `report_answer` tool, giving structured output: question, options,
   answer labels, explanation, confidence and the pixel centre of each chosen option.
4. The overlay shows the result; with `--auto-click`, `pyautogui` clicks the mapped real-screen coordinates.

Screenshots are sent to the Anthropic API; don't point it at anything confidential.
