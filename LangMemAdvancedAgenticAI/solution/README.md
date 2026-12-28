# UDA-Hub: Universal Decision Agent (LangGraph + LangMem)

A multi-agent customer-support system. For every ticket it decides **how** to handle it: answer from the knowledge base (RAG),
act on the customer's account with database tools, or escalate to a human with a ready-made handoff. First customer: **CultPass**
(subscription for cultural experiences). **All CultPass data and the 16 support articles are synthetic**, written for this project
(the 4 "provided" base articles are stand-ins since the starter files were not available; 12 more were added).

Design document (pattern, diagram, agent roles, routing, RAG, memory, logging): [`agentic/design/architecture.md`](agentic/design/architecture.md)

## How to run
```bash
pip install -r requirements.txt           # Python 3.14.4 was used
cp .env.example .env                      # add OPENAI_API_KEY (+ OPENAI_BASE_URL for Vocareum); delete .env before submitting
# run in order (Jupyter started from this folder):
#   01_external_db_setup.ipynb   CultPass DB   (data/external/cultpass.db)
#   02_core_db_setup.ipynb       UDA-Hub DB    (data/core/udahub.db) + knowledge base with embeddings
#   03_agentic_app.ipynb         end-to-end demo of the workflow
python tests/test_scenarios.py            # 29 assertions over 17 scenarios (live LLM)
python utils.py u001                      # interactive chat as CultPass customer u001 (u001..u008; u005 is blocked)
```
`.db` files are git-ignored and recreated by notebooks 01/02, so they are not part of the submission.

## Structure
```
agentic/
  design/architecture.md      design doc + Mermaid/ASCII diagrams (written before the implementation)
  agents/                     classifier, supervisor, knowledge_agent, account_agent, escalation_agent, memory_agent
  tools/                      kb_tools.py (RAG search), account_tools.py (7 CultPass DB tools)
  workflow.py                 StateGraph built from scratch (no prebuilt agents/graphs) + UDAHub entry class
  memory.py  ticket_store.py  logger.py  schemas.py  config.py
data/external/                CultPass jsonl seeds + cultpass.db (generated)
data/core/                    udahub.db (generated), long_term_memory.json (generated)
data/models/                  SQLAlchemy models: cultpass.py (external), udahub.py (Account, User, Ticket, TicketMetadata, TicketMessage, Knowledge)
tests/test_scenarios.py       outputs/ test_results.json, test_run.txt, events_test_run.jsonl (sample structured log)
```

## How it satisfies the requirements
* **Agents (6) and Supervisor pattern** - Classifier, Supervisor, Knowledge, Account Operations, Escalation, Memory; connected as LangGraph nodes with conditional edges.
* **Routing** uses ticket content *and* metadata (channel, urgency flag, customer tier, repeat contacts, blocked/unknown customer, complexity) via a priority score; every decision is logged with its reason.
* **Knowledge base + escalation** - 16 articles; cosine retrieval; answers only from retrieved articles; confidence = 0.7 x LLM coverage + 0.3 x retrieval strength; escalate if top similarity < 0.30 or confidence < 0.60.
* **Tools** - 7 account tools over the CultPass DB with validation and structured errors; the authenticated customer id is bound into the tools so one customer cannot touch another's data.
* **Memory** - state (`TicketState`), short-term (`thread_id` checkpointer, inspect with `UDAHub.inspect`), persistent conversation history (Ticket/TicketMessage/TicketMetadata tables), long-term semantic memory with **LangMem** (preferences and resolved issues recalled in later sessions).
* **Logging** - `logs/events.jsonl`, one JSON object per event, filterable with `agentic.logger.search_logs`.

## Test results (latest run: `outputs/test_run.txt`, `outputs/test_results.json`)
**29/29 checks pass** over 17 scenarios: KB resolution, off-KB question escalated, off-topic escalated, account lookup, cancellation with and without credit return (DB verified), refund auto-approved / denied by policy / needing a human (DB verified),
blocked and unverified customers, angry legal complaint on social (priority >= 8), multi-turn thread, follow-up on an escalated ticket, long-term memory across sessions, prompt-injection / cross-customer request, and log searchability.

## Honest notes and known limitations
* Bugs found by running it, now fixed: the classifier flagged "how do I reset my password" and "how do I pause..." as account actions (prompt examples added); my seed data had an "attended" reservation for a future experience and a reservation dated after a payment that blocked a refund the test expected (tool was right, data was wrong); the first long-term memory version stored stale balances, near-duplicates and one invented date (the manager now sees only the latest exchange and is told not to store account state).
* Long-term memory still contains some redundancy (the same escalated question can be stored in several phrasings). Memories are only as good as the LangMem/LLM extraction.
* Retrieval is a plain cosine search over 16 articles (no re-ranking, no hybrid search). The 0.30 / 0.60 thresholds were calibrated on this small, synthetic set.
* Off-topic questions are escalated to a human rather than politely declined; this is a design choice that could be changed.
* The LLM is `gpt-4.1-mini` at temperature 0, but outputs can still vary between runs; the tests assert outcomes (DB state, status, route), not exact wording.
* MCP/FastMCP tools (suggested as optional) were not implemented; tools are in-process LangChain tools.
* The checkpointer (`InMemorySaver`) is lost on restart; persistent history lives in the database and long-term memory file.
* Nothing here was tested against real Zendesk/Intercom/Freshdesk integrations.
