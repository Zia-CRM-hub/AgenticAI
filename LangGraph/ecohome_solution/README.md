# EcoHome Energy Advisor (LangGraph)

An AI energy advisor for customers with rooftop solar, an EV and smart appliances. It reads weather forecasts, time-of-use prices,
the customer's own usage/solar history and an energy-saving knowledge base (RAG), then recommends *when* to run devices and
calculates the savings. Built with **LangGraph + LangChain + ChromaDB + SQLAlchemy**.

> **Data note:** usage, solar, weather and tariff data are **synthetic** (fixed seed, mocked tools) stand-ins for real smart-meter and utility feeds.
> History covers 2025-06-01 to 2025-07-31; the agent's "today" is **2025-08-01 (Friday)**. The 8 knowledge-base documents were written for this project.

## Layout
```
ecohome_solution/
  models/energy.py          SQLAlchemy models EnergyUsage, SolarGeneration + DatabaseManager + data generator, tariff and weather models
  data/documents/*.txt      knowledge base (8 documents; 6 added: HVAC, smart-home automation, renewable integration, seasonal, storage, EV charging)
  data/energy_data.db       SQLite database (created by notebook 01)
  data/vectorstore/         ChromaDB store (created by notebook 02)
  tools.py                  6 tools: get_weather_forecast, get_electricity_prices, query_energy_usage, query_solar_generation, search_energy_tips, calculate_energy_savings
  agent.py                  LangGraph agent: Agent(instructions, model) with invoke(question, context)
  01_db_setup.ipynb  02_rag_setup.ipynb  03_run_and_evaluate.ipynb   (all executed, outputs saved)
  outputs/                  test_results.json, energy_patterns.png, evaluation_scores.png
```

## Run
```bash
pip install -r requirements.txt     # Python 3.14.x was used; versions pinned below
cp .env.example .env                # add OPENAI_API_KEY (OPENAI_BASE_URL for Vocareum)
# run notebooks in order: 01_db_setup, 02_rag_setup, 03_run_and_evaluate  (run Jupyter from this folder)
```
Delete `.env` before submitting.

## Architecture
```
START -> agent (LLM bound to tools) --tool calls?--> tools (ToolNode) -> agent -> ... -> END
```
- `AgentState`: `messages` (`add_messages` reducer), `context` (user/home info), `steps` (loop guard, max 10 model calls).
- `Agent._system_message` injects the instructions plus a *current context* block (today's date/weekday, location, devices, tariff), which is how
  relative dates like "tomorrow" or "Wednesday" are resolved correctly.
- Error handling: tool exceptions become messages (`ToolNode(handle_tool_errors=True)`) and every tool also catches its own errors and returns
  `{"error": ...}`; an LLM/API failure returns a polite message instead of crashing the graph; a step limit and a recursion limit stop runaway loops.
- `InMemorySaver` checkpointer with a `thread_id` gives multi-turn memory per conversation.
- RAG: each `[ID] Title` tip is one chunk (`text-embedding-3-small`, cosine). `search_energy_tips` builds the Chroma store from the documents if it doesn't exist and
  otherwise loads it, then returns the top matches with `source` file names that the answer must cite.
- Tariff used by the mocked pricing tool: off-peak 23-07 $0.12, standard $0.22, weekday peak 16-21 $0.38 (no weekend peak).

## Evaluation (notebook 03)
13 test cases (EV charging, thermostat, appliance scheduling, pool pump, solar maximization, cost savings, storage ROI, usage analysis, weather planning,
CO2 impact, and an out-of-scope question). For each, the notebook logs the agent's tool calls and tool outputs (`test_results`), then:
- `evaluate_response(question, response, expected_response)` - LLM judge (structured output) scoring **accuracy, relevance, completeness, usefulness** (1-5) with feedback.
- `evaluate_tool_usage(messages_list, expected_tools)` - **tool appropriateness** and **tool completeness** with feedback.
- `check_citations` (extra) - every cited source file must have been returned by `search_energy_tips`.
- `generate_evaluation_report` / `display_evaluation_report` - aggregate scores, per-category scores, strengths, weaknesses, recommendations.

Latest run (`outputs/test_results.json`): overall **98.2/100**; accuracy 5, relevance 5,
completeness 5, usefulness 4.92 (of 5); tool appropriateness 0.95,
tool completeness 0.96; citation validity 1.0.

| # | Category | Response (1-5) | Tool approp. | Tool compl. |
|---|---|---|---|---|
| 1 | EV charging | 5.0 | 0.8 | 1.0 |
| 2 | Thermostat | 5.0 | 1.0 | 1.0 |
| 3 | Usage analysis | 5.0 | 1.0 | 1.0 |
| 4 | Appliance scheduling | 5.0 | 1.0 | 1.0 |
| 5 | Pool pump | 5.0 | 1.0 | 1.0 |
| 6 | Solar maximization | 5.0 | 1.0 | 1.0 |
| 7 | Cost savings | 5.0 | 1.0 | 0.5 |
| 8 | Appliance scheduling | 5.0 | 1.0 | 1.0 |
| 9 | Storage ROI | 5.0 | 1.0 | 1.0 |
| 10 | Usage analysis | 5.0 | 1.0 | 1.0 |
| 11 | Weather planning | 5.0 | 0.83 | 1.0 |
| 12 | Environmental impact | 5.0 | 0.75 | 1.0 |
| 13 | Out of scope | 4.75 | 1.0 | 1.0 |

### Honest caveats and issues found while testing
- **Fabricated citations (fixed).** The first run scored ~97/100 yet the agent cited files that don't exist (e.g. `dishwasher_scheduling.txt`), sometimes without calling
  `search_energy_tips`. The judge only compares against expected key points, so it missed this. Fix: the prompt now requires calling `search_energy_tips` every time and citing only returned
  sources, and the new `check_citations` metric verifies it (now 100%).
- **My expected answer was wrong for test 7 (fixed).** I had treated 505 kWh as two months of EV use; it is July only. After correcting it the agent's ~$110/month matches the data.
  An earlier run overstated it ($151) by assuming 30 charges at peak price, so numeric estimates vary between runs.
- Scores are LLM-judged by the same model family (`gpt-4.1-mini`) with expected answers I wrote, so they are optimistic; treat them as regression signals, not absolute quality.
- Weather, prices and usage are mocked/synthetic. Nothing was tested against real APIs.

## Optional extras included
Data-visualization charts (`outputs/energy_patterns.png`, `outputs/evaluation_scores.png`), a CO2 estimate (0.4 kg/kWh assumption), and a payback calculation for upfront costs.

## Package versions
See `requirements.txt` (generated from the environment used for the executed notebooks).
