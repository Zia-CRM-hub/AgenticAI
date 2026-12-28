# UDA-Hub Architecture Design

UDA-Hub (Universal Decision Agent) plugs into a customer's support stack and decides, for every ticket, **how** to
handle it: answer from the knowledge base, act on the customer's account, or hand it to a human with a ready-made summary.
The first customer is **CultPass** (a subscription for cultural experiences). All CultPass data in this repo is synthetic.

## 1. Pattern: Supervisor (hub-and-spoke) with specialist agents

A **Supervisor** owns routing. Specialists never call each other directly; they report back through shared graph state and the
graph's conditional edges decide what runs next.

```mermaid
flowchart TD
    U([Customer message + metadata<br/>channel, urgency flag, thread_id]) --> I[intake<br/>create/continue ticket<br/>load profile, history, long-term memory]
    I --> C[Classifier Agent<br/>category, urgency, sentiment,<br/>complexity, needs account action]
    C --> S{Supervisor Agent<br/>priority score + routing rules}
    S -- informational --> K[Knowledge Agent<br/>RAG + confidence score]
    S -- account action --> A[Account Agent<br/>DB tools]
    S -- complaint / blocked / unverified /<br/>high priority+complexity / already escalated --> E[Escalation Agent<br/>handoff summary, priority, team]
    K -- confident answer --> F[finalize<br/>persist messages + ticket outcome]
    K -- no relevant article / low confidence --> E
    A -- resolved or asks customer to clarify --> F
    A -- policy limit / tool failure --> E
    E --> F
    F --> M[Memory Agent<br/>LangMem write to long-term store]
    M --> X([END - reply returned])
    KB[(Knowledge table<br/>embeddings)] -.-> K
    DB[(CultPass DB)] -.-> A
    LTM[(Long-term memory store)] -.-> I
    M -.-> LTM
    T[(Ticket DB: Ticket, TicketMetadata,<br/>TicketMessage)] -.-> F
```

```
customer msg -> intake -> classify -> SUPERVISOR --+--> knowledge_agent --(confident)--> finalize --> memory_update -> END
                                                   |            \--(not confident)--> escalation_agent -/
                                                   +--> account_agent ---(done)------> finalize
                                                   |            \--(needs human)-----> escalation_agent -/
                                                   +--> escalation_agent -----------------------------> finalize
```

## 2. Agents and responsibilities (6 agents)

| Agent | File | Responsibility | Output |
|---|---|---|---|
| **Classifier** | `agents/classifier.py` | Reads the latest message (+ conversation for follow-ups) and classifies it. | `TicketClassification` (category, urgency, sentiment, complexity, requires_account_action, confidence) |
| **Supervisor** | `agents/supervisor.py` | Computes a priority score from classification + metadata and chooses the route. Deterministic rules so each decision is explainable and logged. | route + reason + priority score |
| **Knowledge (Resolver)** | `agents/knowledge_agent.py` | Retrieves articles (RAG), answers **only** from them, scores confidence, decides resolve vs escalate. | answer, article ids, confidence |
| **Account Operations** | `agents/account_agent.py` | Tool-calling loop over CultPass DB tools (lookup, cancel reservation, pause/resume/cancel subscription, payments, refund requests). Uses the KB tool for policies. | structured result: resolved / needs_human / reply |
| **Escalation** | `agents/escalation_agent.py` | Writes the human handoff: summary, reason, P1-P4 priority, team, next steps, and an honest customer message. | `EscalationSummary` |
| **Memory** | `agents/memory_agent.py` + `memory.py` | Recalls long-term memories before the turn; after the turn writes new/updated memories with LangMem. | memories |

## 3. State, information flow and message passing

`TicketState` (a LangGraph `TypedDict`) is the shared blackboard. Key fields: `messages` (reducer `add_messages`, the
short-term conversation), `ticket_id`, `status`, `profile`, `memories`, `past_tickets`, `classification`, `priority_score`,
`route`, `retrieval`, `account`, `needs_escalation`, `reply`, and `trace` (reducer `operator.add`: every node that ran).
Each node returns a partial state update; conditional edges read `route` / `needs_escalation`.

Short-term memory: the graph is compiled with a checkpointer and every call uses `thread_id`. One chat session = one thread =
one ticket. `UDAHub.inspect(thread_id)` shows messages, route, tools used and trace for that thread.

## 4. Routing logic (Supervisor)

Priority score = urgency (low 1, medium 3, high 5, critical 7; or the customer-supplied urgency flag if higher) + sentiment
(negative +1, angry +2) + premium tier +1 + repeat contact on the same category +1.5 + social channel +1 + high complexity +1.

Rules, evaluated in order:
1. Ticket already **escalated** -> escalation agent (append follow-up for the human team).
2. Customer **not found** in CultPass -> escalation (cannot verify identity).
3. Customer account **blocked** -> escalation (only humans act on blocked accounts).
4. Category **complaint** (anger, legal, safety) or low-confidence "other" -> escalation.
5. Priority >= 8 **and** high complexity -> escalation.
6. `requires_account_action` -> **account agent**.
7. Otherwise -> **knowledge agent**.

After a specialist runs, a second decision point can divert to escalation (see section 6).

## 5. Inputs and outputs

Input: `UDAHub.handle(user_id, message, thread_id=None, channel="chat"|"email"|"social", urgency_flag=None)`.
`user_id` is the authenticated CultPass customer id supplied by the platform. Output: dict with `reply`, `ticket_id`, `status`
(`resolved` / `escalated` / `open` when waiting for the customer), `route`, `classification`, `priority_score`, `confidence`,
`tools_used`, `retrieval`, `memories_used`.

## 6. Knowledge retrieval (RAG), confidence and escalation

* **Indexing (notebook 02):** each article in `data/external/cultpass_articles.jsonl` is stored in the core DB table `Knowledge`
  with an embedding (`text-embedding-3-small`, JSON column).
* **Retrieval:** the query (short follow-ups are enriched with the previous customer message) is embedded and scored with cosine
  similarity against all article vectors; the top 3 and their scores are returned (`agentic/tools/kb_tools.py`).
* **Grounded answer:** the Knowledge agent sees only those articles and must answer from them, otherwise `can_answer=false`.
* **Confidence:** `confidence = 0.7 * LLM self-assessed coverage + 0.3 * retrieval strength`, where retrieval strength rescales the top similarity from 0.2-0.5 to 0-1.
* **Escalate when:** top similarity < 0.30 (nothing relevant; the LLM is not even asked), or `can_answer=false`, or confidence < 0.60.
  Thresholds live in `agentic/config.py`. Calibration on the 16 articles: relevant queries scored 0.38-0.53; irrelevant 0.07-0.18.

## 7. Tools (database abstraction)

`agentic/tools/account_tools.py` wraps the CultPass database; no agent writes SQL. Tools are created **per ticket with the authenticated
customer id bound in**, so the model cannot access another customer's data (it only supplies record ids, which are checked to belong to the customer).

| Tool | Operation | Guard rails |
|---|---|---|
| `get_account_info`, `get_subscription`, `list_reservations`, `list_payments` | read | scoped to the bound customer |
| `cancel_reservation(id)` | write | only `confirmed`; credits returned only if > 24 h before start |
| `update_subscription_status(action)` | write | pause / resume / cancel; rejects no-ops and re-activating cancelled plans |
| `request_billing_refund(payment_id, reason)` | write | auto-approve only paid, <= $20, <= 14 days, no credits used since; duplicates and > $20 return `needs_human` |
| `search_knowledge_base(query)` | read | returns scores so policies can be cited |

All tools return structured dicts, validate input and never raise (errors come back as `{"error": ...}`).
MCP/FastMCP was considered and not used; the tools are plain LangChain tools in-process to keep the project self-contained.

## 8. Memory

| Type | Mechanism | Used for |
|---|---|---|
| State (one execution) | `TicketState` | passing results between agents |
| Short-term (session) | checkpointer keyed by `thread_id` + `messages` | multi-turn context ("and what about the credits?") |
| Conversation history (persistent) | `Ticket`, `TicketMessage`, `TicketMetadata` tables | audit, returning customers (previous tickets are loaded into the context of escalations), repeat-contact priority |
| Long-term (cross-session) | **LangMem** `create_memory_store_manager` over a LangGraph `InMemoryStore` with embedding index, mirrored to `data/core/long_term_memory.json` | preferences and resolved issues, recalled by **semantic search** at intake and injected into the Knowledge/Account/Escalation prompts |

Only the latest exchange plus the ticket outcome is passed to the memory manager, which is told not to store volatile account
state (balances) or to invent facts.

## 9. Logging

Every decision is appended to `logs/events.jsonl` as one JSON object (`ts, event, ticket_id, thread_id, agent, data`). Events:
`intake, classification, routing, retrieval, tool_call, tool_error, account_result, escalation, escalation_followup, outcome,
memory_write, memory_error, error, fatal_error`. `agentic.logger.search_logs(event=..., ticket_id=...)` filters them.

## 10. Error handling and edge cases

* Classifier failure -> default "other / low confidence" classification, which routes to a human.
* Account agent exception or tool failure -> escalation; tool errors are returned to the model as data, not raised.
* Any unhandled exception in the graph -> logged as `fatal_error`, ticket marked escalated, customer gets an apology and a human follow-up.
* Unknown or blocked customers, off-topic questions, follow-ups on escalated tickets, prompt-injection / cross-customer requests
  are all covered by test scenarios (`tests/test_scenarios.py`).
