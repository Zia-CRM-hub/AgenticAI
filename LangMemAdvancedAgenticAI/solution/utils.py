"""Helpers: chat interface for manual testing.   Usage:  python utils.py <customer_id>   (e.g. u001)"""
import json
import sys
import uuid


def setup_core_db(reset: bool = True) -> dict:
    """Create the UDA-Hub core DB (Account, User, Ticket, TicketMetadata, TicketMessage, Knowledge), import the CultPass
    users, and load cultpass_articles.jsonl into Knowledge with embeddings."""
    from agentic.config import get_embeddings
    from data.models.cultpass import _jsonl
    from data.models.udahub import UDAHUB_DB, Account, Base, Knowledge, User, get_session_factory
    if reset and UDAHUB_DB.exists():
        UDAHUB_DB.unlink()
    S = get_session_factory()
    arts = _jsonl("cultpass_articles.jsonl")
    vecs = get_embeddings().embed_documents([a["title"] + ". " + a["content"] for a in arts])
    with S() as s:
        s.add(Account(id="cultpass", name="CultPass"))
        s.add_all([User(account_id="cultpass", external_user_id=u["id"], name=u["full_name"], email=u["email"])
                   for u in _jsonl("cultpass_users.jsonl")])
        s.add_all([Knowledge(id=a["id"], account_id="cultpass", title=a["title"], content=a["content"], tags=a["tags"],
                             embedding=json.dumps(v)) for a, v in zip(arts, vecs)])
        s.commit()
        return {t.name: s.execute(t.select()).fetchall().__len__() for t in Base.metadata.sorted_tables}


def reset_everything() -> None:
    """Fresh databases, long-term memory and logs (used by the test-suite for reproducible runs)."""
    from agentic.config import LOG_FILE, MEMORY_FILE
    from data.models.cultpass import setup_external_db
    setup_external_db()
    setup_core_db()
    for f in (LOG_FILE, MEMORY_FILE):
        if f.exists():
            f.unlink()


def chat_interface(hub, user_id: str, channel: str = "chat"):
    """Simple REPL. One chat session == one thread == one ticket. Type 'new' for a new ticket, 'quit' to exit."""
    thread = f"thread-{uuid.uuid4().hex[:8]}"
    print(f"UDA-Hub chat as customer {user_id}. Commands: 'new' = new ticket, 'quit'.")
    while True:
        msg = input("You: ").strip()
        if msg.lower() in ("quit", "exit", ""):
            break
        if msg.lower() == "new":
            thread = f"thread-{uuid.uuid4().hex[:8]}"
            print("(new ticket started)")
            continue
        r = hub.handle(user_id, msg, thread_id=thread, channel=channel)
        print(f"Agent [{r.get('route')} | {r['status']} | ticket #{r['ticket_id']}]: {r['reply']}\n")


if __name__ == "__main__":
    from agentic.workflow import UDAHub
    chat_interface(UDAHub(), sys.argv[1] if len(sys.argv) > 1 else "u001")
