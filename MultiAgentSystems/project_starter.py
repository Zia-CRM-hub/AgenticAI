"""Beaver's Choice Paper Company - multi-agent inventory, quoting and sales system.

Framework: smolagents (ToolCallingAgent + managed agents). Four agents (limit is five):

    orchestrator_agent  - reads the customer request, delegates, writes the customer-facing reply
    inventory_agent     - stock levels, supplier delivery estimates, reordering
    quoting_agent       - quote history lookup, catalog prices, bulk-discount pricing
    sales_agent         - finalises sales transactions and runs financial health checks

Sections: 1) configuration  2) database + starter helper functions  3) agent tools
          4) agents  5) evaluation harness (writes test_results.csv)

Run:  python project_starter.py        (needs OPENAI_API_KEY and OPENAI_BASE_URL in .env)
"""
import os
import random
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Optional

import pandas as pd
from dotenv import find_dotenv, load_dotenv
from smolagents import OpenAIServerModel, ToolCallingAgent, tool

# =============================================================================================
# 1. CONFIGURATION
# =============================================================================================
HERE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(HERE, "beavers_choice.db")
SAMPLE_REQUESTS_CSV = os.path.join(HERE, "quote_requests_sample.csv")
TEST_RESULTS_CSV = os.path.join(HERE, "test_results.csv")

START_DATE = "2025-01-01"      # opening inventory is booked on this date
INITIAL_CASH = 50000.0
SUPPLIER_COST_RATIO = 0.60     # the company buys stock at 60% of the list price
MODEL_ID = "gpt-4.1-mini"

# Catalog: (item_name, category, list_price per unit, min_stock_level)
CATALOG = [
    ("A4 paper", "paper", 0.05, 200), ("Letter-sized paper", "paper", 0.06, 200),
    ("Cardstock", "paper", 0.15, 150), ("Colored paper", "paper", 0.10, 150),
    ("Glossy paper", "paper", 0.20, 100), ("Matte paper", "paper", 0.18, 100),
    ("Recycled paper", "paper", 0.08, 150), ("Eco-friendly paper", "paper", 0.12, 100),
    ("Poster paper", "large-format", 0.25, 80), ("Construction paper", "paper", 0.07, 150),
    ("Kraft paper", "specialty", 0.10, 100), ("Banner paper", "large-format", 0.30, 50),
    ("Paper plates", "party", 0.10, 200), ("Paper cups", "party", 0.08, 200),
    ("Paper napkins", "party", 0.02, 300), ("Party streamers", "party", 0.05, 100),
    ("Envelopes", "office", 0.05, 200), ("Sticky notes", "office", 0.03, 200),
    ("Flyers", "office", 0.15, 100), ("Wrapping paper", "specialty", 0.12, 100),
]

# Historical quotes the quoting agent can learn from
HISTORICAL_QUOTES = [
    ("200 sheets of A4 paper for a school fundraiser", 9.50, "5% volume discount applied to 200 units.", "2025-01-10", "teacher", "small", "fundraiser"),
    ("500 sheets of glossy paper for a restaurant menu print run", 90.00, "10% discount on 500 units; glossy list price $0.20.", "2025-01-15", "restaurant owner", "medium", "menu printing"),
    ("1000 paper plates and 1000 paper cups for a wedding", 153.00, "15% bulk discount on 2000 party units.", "2025-01-22", "event planner", "large", "wedding"),
    ("300 colored paper and 200 construction paper for a kids workshop", 35.00, "5% discount on each line.", "2025-02-03", "community center", "small", "workshop"),
    ("2000 sheets of recycled paper for an office", 136.00, "15% bulk discount, recycled paper list price $0.08.", "2025-02-11", "office manager", "large", "office supply"),
    ("100 flyers for a bake sale", 14.25, "5% discount on 100 units of flyers.", "2025-02-18", "bakery owner", "small", "promotion"),
    ("600 poster paper for a conference", 135.00, "10% discount on 600 units of poster paper.", "2025-02-25", "conference organizer", "medium", "conference"),
    ("50 banner paper rolls for a parade", 15.00, "No volume discount under 100 units.", "2025-03-04", "city events office", "small", "parade"),
    ("1500 envelopes for a mailing campaign", 63.75, "15% bulk discount on 1500 units.", "2025-03-12", "marketing manager", "large", "mailing"),
    ("400 cardstock for wedding invitations", 57.00, "5% discount on 400 units of cardstock.", "2025-03-20", "event planner", "medium", "wedding"),
    ("250 sticky notes and 250 A4 paper for a startup", 18.55, "5% discount on both lines.", "2025-03-27", "startup founder", "small", "office supply"),
]


def parse_date(date_str: str) -> datetime:
    """Parse an ISO (YYYY-MM-DD) date string."""
    return datetime.strptime(date_str[:10], "%Y-%m-%d")


# =============================================================================================
# 2. DATABASE + STARTER HELPER FUNCTIONS
# =============================================================================================
def _connect() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def init_database(reset: bool = True) -> None:
    """Create the SQLite database (inventory catalog, transactions, quote history) and seed it.

    Opening stock is booked as 'stock_orders' on START_DATE; opening cash is INITIAL_CASH.
    Seeded with a fixed random seed so every run starts from the same state.
    """
    if reset and os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    with _connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS inventory (
            item_name TEXT PRIMARY KEY, category TEXT, unit_price REAL, min_stock_level INTEGER)""")
        con.execute("""CREATE TABLE IF NOT EXISTS transactions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, item_name TEXT, transaction_type TEXT,
            units INTEGER, price REAL, transaction_date TEXT)""")
        con.execute("""CREATE TABLE IF NOT EXISTS quote_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT, request_text TEXT, total_amount REAL,
            quote_explanation TEXT, order_date TEXT, job_type TEXT, order_size TEXT, event_type TEXT)""")
        if con.execute("SELECT COUNT(*) FROM inventory").fetchone()[0] == 0:
            rng = random.Random(137)
            for name, category, price, min_stock in CATALOG:
                con.execute("INSERT INTO inventory VALUES (?,?,?,?)", (name, category, price, min_stock))
                stock = rng.randint(300, 900)
                if name in ("Banner paper", "Sticky notes"):
                    stock = rng.randint(40, 90)          # deliberately low: forces reorders in tests
                con.execute(
                    "INSERT INTO transactions (item_name, transaction_type, units, price, transaction_date) "
                    "VALUES (?,?,?,?,?)",
                    (name, "stock_orders", stock, round(stock * price * SUPPLIER_COST_RATIO, 2), START_DATE))
            con.executemany(
                "INSERT INTO quote_history (request_text, total_amount, quote_explanation, order_date, "
                "job_type, order_size, event_type) VALUES (?,?,?,?,?,?,?)", HISTORICAL_QUOTES)


def create_transaction(item_name: str, transaction_type: str, quantity: int, price: float, date: str) -> int:
    """Record a 'stock_orders' (cash out, stock in) or 'sales' (cash in, stock out) transaction.

    Refuses a sale that would take stock below zero as of the transaction date. Returns the new row id.
    """
    if transaction_type not in ("stock_orders", "sales"):
        raise ValueError("transaction_type must be 'stock_orders' or 'sales'")
    if quantity <= 0:
        raise ValueError("quantity must be positive")
    if transaction_type == "sales" and get_stock_level(item_name, date) < quantity:
        raise ValueError(f"Insufficient stock of {item_name} on {date} for a sale of {quantity}")
    with _connect() as con:
        cur = con.execute(
            "INSERT INTO transactions (item_name, transaction_type, units, price, transaction_date) "
            "VALUES (?,?,?,?,?)", (item_name, transaction_type, int(quantity), float(price), date))
        return cur.lastrowid


def get_stock_level(item_name: str, as_of_date: str) -> int:
    """Units of one item in stock on a date: stock_orders received minus sales, up to and including that date."""
    with _connect() as con:
        row = con.execute(
            "SELECT COALESCE(SUM(CASE WHEN transaction_type='stock_orders' THEN units ELSE -units END), 0) "
            "FROM transactions WHERE item_name=? AND transaction_date<=?", (item_name, as_of_date)).fetchone()
    return int(row[0])


def get_all_inventory(as_of_date: str) -> Dict[str, int]:
    """Snapshot {item_name: units_in_stock} of every item with stock > 0 on a date."""
    with _connect() as con:
        rows = con.execute(
            "SELECT i.item_name, COALESCE(SUM(CASE WHEN t.transaction_type='stock_orders' THEN t.units "
            "ELSE -t.units END),0) FROM inventory i LEFT JOIN transactions t ON t.item_name=i.item_name "
            "AND t.transaction_date<=? GROUP BY i.item_name", (as_of_date,)).fetchall()
    return {name: int(units) for name, units in rows if units > 0}


def get_supplier_delivery_date(input_date_str: str, quantity: int) -> str:
    """Estimated supplier delivery date for a reorder placed on a date (bigger orders take longer).

    <=10 units: same day, <=100: 1 day, <=1000: 4 days, more: 7 days.
    """
    days = 0 if quantity <= 10 else 1 if quantity <= 100 else 4 if quantity <= 1000 else 7
    return (parse_date(input_date_str) + timedelta(days=days)).strftime("%Y-%m-%d")


def get_cash_balance(as_of_date: str) -> float:
    """Cash on a date: opening cash + sales revenue - restock purchases, up to and including that date.

    The opening stock (booked on START_DATE) was paid for before the books start, so it is not deducted.
    """
    with _connect() as con:
        sales = con.execute("SELECT COALESCE(SUM(price),0) FROM transactions WHERE transaction_type='sales' "
                            "AND transaction_date<=?", (as_of_date,)).fetchone()[0]
        purchases = con.execute("SELECT COALESCE(SUM(price),0) FROM transactions WHERE "
                                "transaction_type='stock_orders' AND transaction_date>? AND transaction_date<=?",
                                (START_DATE, as_of_date)).fetchone()[0]
    return round(INITIAL_CASH + sales - purchases, 2)


def generate_financial_report(as_of_date: str) -> Dict:
    """Company-wide report: cash, inventory value at cost, total assets, per-item stock, top sellers."""
    inventory = get_all_inventory(as_of_date)
    with _connect() as con:
        prices = dict(con.execute("SELECT item_name, unit_price FROM inventory").fetchall())
        mins = dict(con.execute("SELECT item_name, min_stock_level FROM inventory").fetchall())
        top = con.execute(
            "SELECT item_name, SUM(units), ROUND(SUM(price),2) FROM transactions WHERE transaction_type='sales' "
            "AND transaction_date<=? GROUP BY item_name ORDER BY SUM(price) DESC LIMIT 5", (as_of_date,)).fetchall()
    inventory_value = round(sum(u * prices[i] * SUPPLIER_COST_RATIO for i, u in inventory.items()), 2)
    cash = get_cash_balance(as_of_date)
    return {
        "as_of_date": as_of_date, "cash_balance": cash, "inventory_value": inventory_value,
        "total_assets": round(cash + inventory_value, 2),
        "low_stock_items": {i: u for i, u in inventory.items() if u < mins[i]},
        "inventory_summary": inventory,
        "top_selling_products": [{"item": n, "units": u, "revenue": r} for n, u, r in top],
    }


def search_quote_history(search_terms: List[str], limit: int = 5) -> List[Dict]:
    """Find past quotes whose request text, event, job or explanation match any search term (newest first)."""
    if not search_terms:
        return []
    clauses = " OR ".join(["LOWER(request_text || ' ' || quote_explanation || ' ' || job_type || ' ' || "
                           "event_type) LIKE ?"] * len(search_terms))
    params = [f"%{t.lower()}%" for t in search_terms] + [limit]
    with _connect() as con:
        rows = con.execute(f"SELECT request_text, total_amount, quote_explanation, order_date, job_type, "
                           f"order_size, event_type FROM quote_history WHERE {clauses} "
                           f"ORDER BY order_date DESC LIMIT ?", params).fetchall()
    keys = ["request_text", "total_amount", "quote_explanation", "order_date", "job_type", "order_size", "event_type"]
    return [dict(zip(keys, r)) for r in rows]


def get_catalog_price(item_name: str) -> Optional[float]:
    """List price per unit for a catalog item (None if the company does not sell it)."""
    with _connect() as con:
        row = con.execute("SELECT unit_price FROM inventory WHERE LOWER(item_name)=LOWER(?)", (item_name,)).fetchone()
    return float(row[0]) if row else None


def canonical_item_name(item_name: str) -> Optional[str]:
    """Match a customer's wording to the exact catalog name (case-insensitive); None if not sold."""
    with _connect() as con:
        row = con.execute("SELECT item_name FROM inventory WHERE LOWER(item_name)=LOWER(?)", (item_name.strip(),)).fetchone()
    return row[0] if row else None


# =============================================================================================
# 3. AGENT TOOLS (thin, validated wrappers over the helper functions)
# =============================================================================================
def _discount_pct(quantity: int) -> float:
    """Bulk-discount policy: 5% from 100 units, 10% from 500, 15% from 1000."""
    return 15.0 if quantity >= 1000 else 10.0 if quantity >= 500 else 5.0 if quantity >= 100 else 0.0


# ---- inventory agent tools ----
@tool
def check_stock_level(item_name: str, as_of_date: str) -> dict:
    """Check how many units of one catalog item are in stock on a date.

    Args:
        item_name: Exact catalog item name, e.g. "A4 paper" (see list_inventory for names).
        as_of_date: Date in YYYY-MM-DD format.
    """
    name = canonical_item_name(item_name)
    if name is None:
        return {"found": False, "reason": f"'{item_name}' is not an item we sell."}
    return {"found": True, "item": name, "units_in_stock": get_stock_level(name, as_of_date), "as_of_date": as_of_date}


@tool
def list_inventory(as_of_date: str) -> dict:
    """List every item currently in stock with its unit count (used for catalog names and health checks).

    Args:
        as_of_date: Date in YYYY-MM-DD format.
    """
    return get_all_inventory(as_of_date)


@tool
def get_delivery_estimate(order_date: str, quantity: int) -> str:
    """Estimate the supplier delivery date for a restock order of a given size. Same day up to 10 units,
    1 day up to 100, 4 days up to 1000, 7 days above.

    Args:
        order_date: Date the restock order would be placed, YYYY-MM-DD.
        quantity: Number of units to order.
    """
    return get_supplier_delivery_date(order_date, quantity)


@tool
def order_supplies(item_name: str, quantity: int, order_date: str, needed_by_date: str) -> dict:
    """Reorder stock from the supplier. Refuses if delivery would arrive after needed_by_date, if the
    quantity exceeds 5000 units, or if the cost is more than 40% of cash. Stock arrives on the delivery date.

    Args:
        item_name: Exact catalog item name.
        quantity: Units to order (positive integer).
        order_date: Date the order is placed, YYYY-MM-DD.
        needed_by_date: Latest acceptable delivery date (the customer's deadline), YYYY-MM-DD.
    """
    name = canonical_item_name(item_name)
    if name is None:
        return {"ordered": False, "reason": f"'{item_name}' is not an item we sell."}
    if quantity <= 0 or quantity > 5000:
        return {"ordered": False, "reason": "Quantity must be between 1 and 5000 units."}
    delivery = get_supplier_delivery_date(order_date, quantity)
    if delivery > needed_by_date:
        return {"ordered": False, "reason": f"Supplier delivery would be {delivery}, after the deadline {needed_by_date}."}
    cost = round(quantity * get_catalog_price(name) * SUPPLIER_COST_RATIO, 2)
    cash = get_cash_balance(delivery)
    if cost > 0.4 * cash:
        return {"ordered": False, "reason": f"Order cost ${cost:,.2f} exceeds the purchasing limit (40% of cash)."}
    txn = create_transaction(name, "stock_orders", quantity, cost, delivery)
    return {"ordered": True, "transaction_id": txn, "item": name, "quantity": quantity, "cost": cost,
            "delivery_date": delivery}


# ---- quoting agent tools ----
@tool
def find_similar_quotes(search_terms: str) -> list:
    """Search historical quotes for similar jobs/events to guide pricing.

    Args:
        search_terms: Comma-separated keywords, e.g. "wedding, cardstock".
    """
    return search_quote_history([t.strip() for t in search_terms.split(",") if t.strip()], limit=5)


@tool
def calculate_quote(item_name: str, quantity: int) -> dict:
    """Price one line item with the bulk-discount policy (5% from 100 units, 10% from 500, 15% from 1000).
    Always use this tool for prices; never do price math yourself.

    Args:
        item_name: Exact catalog item name.
        quantity: Number of units the customer wants.
    """
    name = canonical_item_name(item_name)
    if name is None:
        return {"quotable": False, "reason": f"'{item_name}' is not an item we sell."}
    if quantity <= 0:
        return {"quotable": False, "reason": "Quantity must be positive."}
    list_price = get_catalog_price(name)
    disc = _discount_pct(quantity)
    unit = round(list_price * (1 - disc / 100), 4)
    return {"quotable": True, "item": name, "quantity": quantity, "list_unit_price": list_price,
            "discount_percent": disc, "discounted_unit_price": unit, "total_price": round(unit * quantity, 2)}


# ---- sales agent tools ----
@tool
def fulfill_order(item_name: str, quantity: int, total_price: float, request_date: str, deadline_date: str) -> dict:
    """Finalise a sale and update the database, but only if stock (including restock deliveries already
    scheduled) covers the quantity on or before the customer's deadline. Otherwise the sale is rejected.

    Args:
        item_name: Exact catalog item name.
        quantity: Units sold.
        total_price: Agreed total price for this line (from calculate_quote).
        request_date: Date of the request, YYYY-MM-DD.
        deadline_date: Date the customer needs the goods by, YYYY-MM-DD.
    """
    name = canonical_item_name(item_name)
    if name is None:
        return {"fulfilled": False, "reason": f"'{item_name}' is not an item we sell."}
    day, last = parse_date(request_date), parse_date(deadline_date)
    while day <= last:                                    # earliest date within the deadline with enough stock
        d = day.strftime("%Y-%m-%d")
        if get_stock_level(name, d) >= quantity:
            txn = create_transaction(name, "sales", quantity, total_price, d)
            return {"fulfilled": True, "transaction_id": txn, "item": name, "quantity": quantity,
                    "total_price": total_price, "ship_date": d}
        day += timedelta(days=1)
    return {"fulfilled": False, "reason": f"Not enough {name} in stock ({get_stock_level(name, deadline_date)} "
                                          f"available by {deadline_date}) to deliver {quantity} units in time."}


@tool
def check_cash_balance(as_of_date: str) -> float:
    """Current company cash balance (internal use: health check before large orders; never tell customers).

    Args:
        as_of_date: Date in YYYY-MM-DD format.
    """
    return get_cash_balance(as_of_date)


@tool
def financial_report(as_of_date: str) -> dict:
    """Company financial and inventory report: cash, inventory value, low-stock items, top sellers
    (internal use only).

    Args:
        as_of_date: Date in YYYY-MM-DD format.
    """
    return generate_financial_report(as_of_date)


# =============================================================================================
# 4. AGENTS
# =============================================================================================
def build_agents() -> ToolCallingAgent:
    """Create the four agents and return the orchestrator (which manages the three workers)."""
    load_dotenv(find_dotenv(), override=True)
    model = OpenAIServerModel(model_id=MODEL_ID, api_base=os.getenv("OPENAI_BASE_URL"),
                              api_key=os.getenv("OPENAI_API_KEY"), temperature=0)

    inventory_agent = ToolCallingAgent(
        tools=[check_stock_level, list_inventory, get_delivery_estimate, order_supplies], model=model,
        name="inventory_agent", max_steps=8,
        description="Checks stock levels, estimates supplier delivery dates and reorders supplies. Give it an item, "
                    "quantity, the request date and the customer's deadline; it reports stock, whether a restock can "
                    "arrive in time, and places the restock order when asked.",
        instructions="You manage inventory. Use exact catalog item names. Only place a restock order when the "
                     "task explicitly asks you to, and always pass the customer's deadline as needed_by_date. "
                     "Report numbers exactly as the tools return them.")

    quoting_agent = ToolCallingAgent(
        tools=[find_similar_quotes, calculate_quote], model=model, name="quoting_agent", max_steps=8,
        description="Prices customer requests. Give it the items and quantities; it checks similar past quotes and "
                    "returns a priced quote per line with bulk discounts and the total.",
        instructions="You write quotes. First look up similar past quotes for context, then price EVERY line with "
                     "calculate_quote (never compute prices yourself). Return per-line prices, discounts, and the "
                     "total, plus a one-sentence rationale. Items we do not sell cannot be quoted.")

    sales_agent = ToolCallingAgent(
        tools=[fulfill_order, check_cash_balance, financial_report], model=model, name="sales_agent", max_steps=8,
        description="Finalises sales: records each sold line in the database if stock can be delivered by the "
                    "deadline, and runs internal financial health checks. Give it item, quantity, agreed total "
                    "price, request date and deadline for each line.",
        instructions="You finalise sales. Call fulfill_order once per line with the agreed price. For orders "
                     "with a total above $200, first run check_cash_balance and financial_report as a health "
                     "check. Report exactly which lines were fulfilled (with ship date) and which were rejected "
                     "(with the tool's reason).")

    orchestrator = ToolCallingAgent(
        tools=[], model=model, managed_agents=[inventory_agent, quoting_agent, sales_agent],
        name="orchestrator_agent", max_steps=14,
        instructions=f"""You are the customer-facing orchestrator for the Beaver's Choice Paper Company.
Catalog items (use these exact names): {', '.join(c[0] for c in CATALOG)}.

For every customer request (today's date is given in the request):
1. Work out each line item (map the customer's wording to a catalog name) and quantity, and the delivery deadline
   (if none is given assume 7 days after today). Items not in the catalog cannot be sold: say so and offer the closest catalog alternative.
2. If it is only an inventory question, ask inventory_agent and answer; do not sell anything.
3. Otherwise, ask inventory_agent for stock on the deadline date. If stock is short, ask whether a restock can arrive
   by the deadline. If it can, ask it to order only the shortfall (plus a small buffer is not needed). If it cannot, that line must be rejected: do NOT order stock for lines you will reject.
4. Ask quoting_agent to price the lines you can supply.
5. Ask sales_agent to finalise each line you can supply, giving the agreed price, request date and deadline.
6. Reply to the customer with final_answer: what is fulfilled (items, quantities, price, ship date, total),
   what could not be fulfilled and the clear reason (out of stock, supplier delivery too late, item not sold).
   Explain the bulk discount applied. Discounts above the policy (5% from 100 units, 10% from 500, 15% from 1000) are not available.
NEVER reveal internal data (cash balance, supplier costs, margins, other customers). Be polite and concise.""")
    return orchestrator


def process_request(orchestrator: ToolCallingAgent, request_text: str, request_date: str) -> str:
    """Run one customer request through the multi-agent system and return the customer-facing reply."""
    task = f"Today's date: {request_date}\nCustomer request: {request_text}"
    return str(orchestrator.run(task, reset=True))


# =============================================================================================
# 5. EVALUATION HARNESS
# =============================================================================================
def run_test_scenarios() -> pd.DataFrame:
    """Run every request in quote_requests_sample.csv in date order against ONE shared database, so stock
    and cash carry over between requests, and write test_results.csv."""
    init_database(reset=True)
    requests = pd.read_csv(SAMPLE_REQUESTS_CSV)
    requests["request_date"] = pd.to_datetime(requests["request_date"]).dt.strftime("%Y-%m-%d")
    requests = requests.sort_values("request_date", kind="stable").reset_index(drop=True)
    orchestrator = build_agents()

    initial = generate_financial_report(requests["request_date"].iloc[0])
    print(f"Initial cash: ${initial['cash_balance']:,.2f} | inventory value: ${initial['inventory_value']:,.2f}")
    results = []
    for idx, row in requests.iterrows():
        print(f"\n{'=' * 100}\nRequest {idx + 1}/{len(requests)}  [{row['request_date']}]  {row['request']}\n{'=' * 100}")
        try:
            response = process_request(orchestrator, row["request"], row["request_date"])
        except Exception as exc:  # keep the evaluation going if one request fails
            response = f"[SYSTEM ERROR] {exc}"
        report = generate_financial_report(row["request_date"])
        print(f"\n--- RESPONSE ---\n{response}\n--- cash ${report['cash_balance']:,.2f} | inventory ${report['inventory_value']:,.2f}")
        results.append({"request_id": idx + 1, "request_date": row["request_date"], "request": row["request"],
                        "response": response, "cash_balance": report["cash_balance"],
                        "inventory_value": report["inventory_value"]})
    df = pd.DataFrame(results)
    df.to_csv(TEST_RESULTS_CSV, index=False)
    final = generate_financial_report(requests["request_date"].iloc[-1])
    print(f"\nFinal cash: ${final['cash_balance']:,.2f} | inventory value: ${final['inventory_value']:,.2f}")
    print(f"Top sellers: {final['top_selling_products']}")
    print(f"Results written to {TEST_RESULTS_CSV}")
    return df


if __name__ == "__main__":
    run_test_scenarios()
