# Beaver's Choice Paper Company: Multi-Agent Quoting and Inventory System

**Framework:** smolagents (`ToolCallingAgent` with managed agents) · **Model:** gpt-4.1-mini · **Database:** SQLite
**Files:** `project_starter.py` (the single source file), `workflow_diagram.png`, `quote_requests_sample.csv`, `test_results.csv`, `outputs/evaluation_run.txt`

> Note on the starter code: the starter file (`project_starter.py`) and the original sample data were not available in my workspace, so I re-created the eight helper functions, the database seeding and the evaluation harness inside the single source file, using the names and behaviour described in the project brief. `quote_requests_sample.csv` is the 20-request file supplied for this evaluation.

---

## 1. The system and why it is built this way

### 1.1 Agents (4 of the maximum 5)

| Agent | Responsibility (no overlap) | Tools → starter helper functions |
|---|---|---|
| **Orchestrator** | Understands the request, extracts items / quantities / deadline, delegates in order, rejects lines that cannot be supplied, writes the customer reply. Has **no** write access to the database. | `review_bookings` (reads back what was actually sold) |
| **Inventory agent** | Stock levels, supplier delivery timing, reordering. | `check_stock_level` → `get_stock_level`; `list_inventory` → `get_all_inventory`; `get_delivery_estimate` → `get_supplier_delivery_date`; `order_supplies` → `get_supplier_delivery_date`, `get_cash_balance`, `create_transaction` |
| **Quoting agent** | Prices only. Never touches stock or sales. | `find_similar_quotes` → `search_quote_history`; `calculate_quote` → catalog price + bulk-discount policy |
| **Sales agent** | Finalises sales and runs internal financial health checks. | `fulfill_order` → `get_stock_level`, `create_transaction`; `check_cash_balance` → `get_cash_balance`; `financial_report` → `generate_financial_report` |

All eight helpers are used: `init_database` (evaluation harness), `create_transaction`, `get_all_inventory`, `get_stock_level`, `get_supplier_delivery_date`, `get_cash_balance`, `generate_financial_report`, `search_quote_history`.

### 1.2 Workflow (see `workflow_diagram.png`)

1. The customer's text request and date arrive at the orchestrator. Code (not the model) parses the delivery deadline and passes it as an ISO date.
2. **Inventory agent:** checks stock by the deadline. If short, it asks the supplier timing; a restock is only ordered if it arrives by the deadline and costs no more than 40% of cash.
3. **Quoting agent:** looks up similar past quotes and prices each supplyable line with the bulk-discount policy (5% from 100 units, 10% from 500, 15% from 1000).
4. **Sales agent:** records each line as a sale only if stock covers it by the deadline. For orders above $200 it first runs the cash-balance and financial-report health checks.
5. The orchestrator calls `review_bookings`, then writes a reply that addresses the customer directly, explains discounts, and gives clear reasons for anything it cannot supply. The code appends an **order confirmation** built directly from the database.

### 1.3 Design decisions

- **One orchestrator + three specialists.** The brief's four jobs (inventory, quoting, sales, coordination) map one-to-one onto agents, which keeps responsibilities distinct and leaves one spare agent slot unused.
- **Deterministic code for anything that must be exact.** Prices, dates, stock checks and database writes are done in Python tools, not by the model. This came directly from problems found in testing (section 3.3).
- **Strict separation of concerns in tools.** The quoting agent cannot sell; the sales agent cannot reorder; only the inventory agent spends money.
- **No internal data to customers.** Cash, supplier costs and margins are only reachable by internal tools and the orchestrator is instructed never to repeat them; the replies were checked for this (section 3.1).

---

## 2. Evaluation results (`test_results.csv`)

The system processed all 20 requests in `quote_requests_sample.csv` in date order against one shared database, so stock and cash carry over from request to request. Opening cash was **$50,000.00**.

| Measure | Result |
|---|---|
| Requests processed / crashes | 20 / 0 |
| Requests that changed the cash balance (rubric: ≥ 3) | **12** |
| Requests with at least one item sold (rubric: ≥ 3 fulfilled) | **14** |
| Requests where nothing could be sold, with a reason given (rubric: ≥ 1) | **6** (#3, #5, #11, #15, #18, #19) |
| Revenue / restock spend | $2,194.46 / $1,375.35 |
| Final cash / inventory value | $50,749.43 / $349.43 |
| Sales booked at $0, or duplicate bookings (database audit) | 0 / 0 |
| Replies using internal wording, wrong-year dates or leaking cash/margins (keyword check) | 0 |
| Order confirmation matches the database | 20 of 20 |

Examples of the behaviour the brief asks for:

- **Fulfilled with explained discount (#1):** 200 glossy paper, 100 cardstock, 100 colored paper shipped April 1 for $61.75, each line with its 5% bulk discount explained.
- **Impossible constraints rejected with a reason (#3, #15):** 10,000 sheets of A4 paper by April 15 is refused because stock is 374 sheets and a single supplier delivery cannot cover it in time; A3 paper and printer reams are refused because they are not in the catalog.
- **Partial fulfilment (#10, #14, #17):** the system supplies what it can by the deadline (for example 297 of 500 glossy sheets) and says why the rest cannot ship.
- **Out-of-catalog items (#2, #5, #20):** balloons, washi tape and tickets are declined politely.

### Strengths
- Bookkeeping is reliable: every sale has the policy price, nothing is booked twice, and restock only happens when it can arrive in time.
- Customer replies explain discounts and rejections and do not expose internal figures.
- The system never crashed and handled very large, impossible and out-of-catalog requests without guessing.

### Weaknesses still present (honest assessment)
- **Prose can disagree with the books.** In #5, #11 and #19 the reply text says an item "can be supplied" or "we have sufficient stock", but nothing was sold, so the appended order confirmation says no items were booked. The confirmation is the accurate part; the orchestrator sometimes finishes without sending every line to the sales agent.
- **Interpretation is inconsistent.** The model maps wording like "colorful construction paper" or "printer paper" to catalog items differently from run to run, so the same request can be fulfilled or declined on different runs.
- **Stock-outs from the opening inventory** (e.g. Cardstock, A4 paper, Glossy paper) mean several large requests cannot be met; the system does not proactively restock before customers ask.
- **Results vary between runs.** LLM output is not deterministic; the counts above are from the final run.

---

## 3. How the requirements were checked, and problems found along the way

### 3.1 Customer-facing output
Replies address the customer ("your order"), give price, bulk-discount reason and ship date per line, and give a plain reason for anything not supplied. An automated check over the 20 replies found no mention of cash balance, margins or supplier costs and no internal terms such as "tool", "agent" or "database".

### 3.2 Framework and tools
smolagents `@tool` functions are thin, validated wrappers over the helper functions. Every tool validates its dates and item names and returns an error the agent can read instead of raising.

### 3.3 Problems the testing found, and the fixes
Running the full dataset repeatedly exposed real defects that a single run would not have shown:

1. **Wrong-year dates.** Agents passed 2024 dates to tools, giving "zero stock" and restock "arrivals" in 2024. *Fix:* dates are validated, the deadline is parsed in code, and tools use the request's own date and deadline.
2. **Sales booked at $0.** The sales tool took the price from the model, which sometimes passed 0. *Fix:* the tool computes the price itself with the same function the quote uses.
3. **Duplicate bookings.** Agents retried tool calls, and in one case a 3,000-sheet order was booked four times and restocked six times while the reply correctly said "one order". *Fix:* each request has an id and a sale or restock is booked at most once per item.
4. **A race condition in that fix.** smolagents runs tool calls in parallel threads, so two identical calls could both pass the duplicate check. *Fix:* the check-and-write is done under a lock, verified by a 16-thread test.
5. **Replies that promised items that were never sold.** *Fix (partial):* a `review_bookings` tool, a rule to describe only booked lines as fulfilled, and a code-generated order confirmation. This removed most mismatches but not all (see weaknesses).

The evaluation now ends with an automatic database audit (zero-priced sales, duplicate bookings, revenue vs restock spend) so these classes of error are caught on every run.

---

## 4. Suggested improvements

1. **Make the order a structured object instead of free text.** Have the orchestrator first produce a validated list of line items (catalog item, quantity, deadline) and then execute each line deterministically through inventory → quote → sale. This removes the interpretation drift and the "reply says yes, books say no" gap, because every parsed line is guaranteed to be attempted and its outcome recorded.
2. **Proactive restocking from the business data.** A scheduled check using `generate_financial_report` (low-stock list and top sellers) could reorder fast-moving items such as Cardstock and A4 paper ahead of demand, so fewer large orders are lost to stock-outs, while keeping a cash reserve.
3. **Smarter, negotiable pricing.** Use the quote history to adjust discounts by customer type and order size, and let a fifth "negotiation" agent offer alternatives (partial shipments, later delivery dates) instead of a flat rejection.
4. **A business-advisor agent** that reads the transactions after each batch and recommends changes (reorder points, discount tiers, items to add to the catalog such as A3 paper or balloons, which customers asked for repeatedly).
