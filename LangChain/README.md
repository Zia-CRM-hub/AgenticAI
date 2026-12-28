# Document Assistant (LangChain + LangGraph)

A multi-agent assistant that answers questions, summarizes documents and performs calculations over
**financial and healthcare documents**. A LangGraph workflow classifies each request and routes it to a
Q&A, Summarization or Calculation agent; every turn ends by updating conversation memory.

> **Data note:** the six documents in `src/retrieval.py` (earnings report, invoice, loan statement,
> visit summary, lab results, insurance EOB) are **synthetic** stand-ins. Healthcare output is
> informational only, not medical advice.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env        # add OPENAI_API_KEY (and OPENAI_BASE_URL for Vocareum)
python main.py              # interactive chat
python main.py --demo       # scripted multi-turn demo covering all three intents
python tests/test_offline.py            # schemas, calculator, prompts, graph nodes (no API)
python tests/test_workflow_mock_llm.py  # full graph with a scripted stand-in LLM (no API)
```
Delete `.env` before submitting. Model: `gpt-4.1-mini` (`DocumentAssistant(model=...)` to change).

## Architecture
```
User input -> classify_intent --(qa)---------------> qa_agent ------------\
                              --(summarization)---> summarization_agent --+-> update_memory -> END
                              --(calculation)-----> calculation_agent ----/
                              --(unknown)---------> qa_agent (default)
```
| File | Role |
|---|---|
| `src/schemas.py` | `AnswerResponse`, `UserIntent` (+ `SummarizationResponse`, `CalculationResponse`, `UpdateMemoryResponse`) |
| `src/retrieval.py` | in-memory keyword retriever + the synthetic documents |
| `src/tools.py` | `ToolLogger`, `calculator`, `document_searcher`, `document_reader`, `document_lister` |
| `src/prompts.py` | intent-classification prompt, three system prompts, `get_chat_prompt_template(intent)` |
| `src/agent.py` | `AgentState`, the five nodes, `create_workflow()` |
| `src/assistant.py` | builds LLM/tools, sets `config["configurable"]`, saves sessions |

## Implementation decisions
- **Structured outputs.** Every LLM decision uses `llm.with_structured_output(Schema)`: intent
  (`UserIntent`), each agent's final answer, and the memory update. Pydantic enforces types:
  `confidence` must be in [0, 1] (`ge/le`), `intent_type` is a `Literal["qa","summarization","calculation","unknown"]`,
  `sources` must be a list of strings. Invalid data raises `ValidationError` (tested in `tests/test_offline.py`).
- **Two-phase agent nodes.** Each agent first runs a tool-calling loop (`llm.bind_tools`, max 6 rounds) so the model can
  search/read documents and call the calculator, then a second call with `with_structured_output` produces the typed response.
  Tool calls cannot be combined with schema-forced output in one call, so splitting them is the reliable pattern.
- **Calculator safety.** Expression must match `^[0-9+\-*/().%\s]+$` (so `**` is allowed, names/calls/quotes are not),
  `eval` runs with empty builtins, errors (including division by zero) return `"Error: ..."` strings instead of raising, and results
  are strings (`"5"`, not `5`; whole floats are shown as ints). The calculation prompt forces the model to use it for *all* arithmetic.
- **Dynamic prompts.** `get_chat_prompt_template(intent)` picks `QA_/SUMMARIZATION_/CALCULATION_SYSTEM_PROMPT`
  (default QA) and returns a `ChatPromptTemplate` with the memory summary, active documents and a `chat_history` placeholder.
- **Runtime objects via config.** The LLM and tools are passed in `config["configurable"]` (with `thread_id`), not stored in state,
  so state stays serializable.

## State and memory
- `AgentState` (TypedDict): `messages` uses the `add_messages` reducer (append-only chat history); `actions_taken` uses
  `operator.add` so each node appends its name. `intent`, `next_step`, `conversation_summary`, `active_documents`,
  `current_response`, `tools_used` are overwritten each turn.
- The graph is compiled with `InMemorySaver` and `thread_id = session_id`, so a follow-up such as "and how much cash did they
  have?" sees earlier messages, the running summary and the active document IDs. Because the reducer accumulates over the
  whole thread, `assistant.py` reports only the current turn's slice of `actions_taken`.
- `update_memory` asks the LLM (structured `UpdateMemoryResponse`) for a refreshed summary and document list.
- **Auto-generated files:** `logs/<session_id>.json` (every tool call: time, tool, input, output) and
  `sessions/<session_id>.json` (each turn: intent, path through the graph, tools used, structured response, reply, memory).
  `InMemorySaver` is lost on restart; the JSON files are the durable record.

## Example conversation (`python main.py --demo`)
```
You: What was Acme Corp's net income in Q3 2024?
  [intent=qa] path=classify_intent -> qa_agent -> update_memory   tools: document_searcher, document_reader
  Assistant: Acme Corp's net income in Q3 2024 was $1,900,000. (source FIN-001)
You: And how much cash did they have?            # follow-up resolved from memory
  [intent=qa] ...  Assistant: $4,300,000 in cash and equivalents. (FIN-001)
You: What is the revenue growth percentage from Q2 to Q3 2024 for Acme?
  [intent=calculation] path=classify_intent -> calculation_agent -> update_memory
  tools: document_reader, calculator   expression: (12500000-11000000)/11000000*100   result: 13.6363636364
You: Summarize the laboratory results for Maria Lopez.
  [intent=summarization] path=classify_intent -> summarization_agent -> update_memory
```
Full live transcript (8 turns, `gpt-4.1-mini`): `outputs/demo_conversation.txt`; matching `logs/demo-session.json` and
`sessions/demo-session.json` were generated by that run.

## Verification status
- `tests/test_offline.py` - schema bounds/literals, calculator incl. injection attempts, prompts, graph nodes: pass.
- `tests/test_workflow_mock_llm.py` - routing, tool loop, memory, log/session files with a scripted LLM (wiring only): pass.
- **Live demo** (`python main.py --demo`): all three intents routed correctly; revenue growth 13.6363636364 and invoice total 10996 were
  produced through the calculator tool; follow-up ("And how much cash did they have?") resolved from memory; off-topic input falls back to Q&A and says
  the documents don't contain it. (`logs/` and `sessions/` also hold nothing from the mock test: they were cleared before the live run.)

### Problems found in live runs and fixed
1. A follow-up turn summarized from memory and invented figures (EPS, gross profit) -> prompts now require re-reading documents every turn, and
   `agent.py` has a grounding guard: if the model tries to answer without calling `document_reader`, it is told to search/read first (max 2 nudges).
2. Q&A answered "not in the documents" without searching (copay was in HLT-003) -> prompt requires retrying searches with other keywords.
3. The LLM listed an invoice number as a document ID -> source/active-document IDs are filtered against the real document IDs in code.

Known limits: keyword retrieval (no embeddings), and the model still decides which documents to read, so wording the guard can't catch is possible.
