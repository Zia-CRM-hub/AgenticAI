"""Long-term (cross-session) memory built on LangMem + a LangGraph store with semantic (embedding) search.

- Writing: langmem.create_memory_store_manager extracts/updates durable facts (preferences, resolved issues)
  from each conversation into the store under namespace ('memories', <customer id>).
- Reading: store.search(namespace, query=...) does semantic retrieval of the most relevant memories.
- Persistence: the in-memory store is mirrored to data/core/long_term_memory.json after each write and reloaded
  at start-up, so memories survive restarts.
"""
import json
from typing import List

from langgraph.store.memory import InMemoryStore
from langmem import create_memory_store_manager

from agentic.config import MEMORY_FILE, get_embeddings, get_llm
from agentic.logger import log_event

INSTRUCTIONS = """You maintain long-term memory about a customer of a subscription app (CultPass) from support conversations.
STORE only durable facts that will still matter in a future conversation:
- stated preferences (contact channel, language, interests, accessibility needs);
- the TYPE of issue the customer had and how it was resolved or escalated (e.g. "Asked for a refund of a $34 charge; escalated to billing");
- account decisions the customer made (e.g. "Paused subscription in August because of travel").
DO NOT store: credit balances, reservation lists, prices or any other account state that tools can look up (it goes stale);
generic FAQ answers; anything that is not stated in the conversation. Never invent or infer dates, amounts or names.
Before adding a memory, check the existing memories: UPDATE the existing one if it covers the same fact instead of adding
a near-duplicate. One short, self-contained sentence per memory. Never store passwords, card numbers or other secrets."""


class LongTermMemory:
    def __init__(self):
        emb = get_embeddings()
        self.store = InMemoryStore(index={"dims": 1536, "embed": emb})
        self.manager = create_memory_store_manager(get_llm(), namespace=("memories", "{user_id}"),
                                                   store=self.store, instructions=INSTRUCTIONS)
        self._load()

    # ---- persistence
    def _load(self):
        if MEMORY_FILE.exists():
            for item in json.loads(MEMORY_FILE.read_text(encoding="utf-8")):
                self.store.put(tuple(item["namespace"]), item["key"], item["value"])

    def _dump(self):
        items = [{"namespace": list(i.namespace), "key": i.key, "value": i.value}
                 for i in self.store.search(("memories",), limit=1000)]
        MEMORY_FILE.parent.mkdir(parents=True, exist_ok=True)
        MEMORY_FILE.write_text(json.dumps(items, indent=1), encoding="utf-8")

    # ---- API
    def recall(self, user_id: str, query: str, limit: int = 4) -> List[str]:
        try:
            hits = self.store.search(("memories", user_id), query=query, limit=limit)
        except Exception as e:  # noqa: BLE001
            log_event("memory_error", agent="memory_agent", op="recall", error=str(e))
            return []
        return [h.value.get("content", {}).get("content", str(h.value.get("content"))) if isinstance(h.value.get("content"), dict)
                else str(h.value.get("content", h.value)) for h in hits]

    def all_for(self, user_id: str) -> List[str]:
        return self.recall(user_id, "customer", limit=50)

    def remember(self, user_id: str, conversation: List[dict], ticket_id=None, thread_id=None) -> int:
        """Run the LangMem manager over the conversation; returns number of memory operations."""
        try:
            ops = self.manager.invoke({"messages": conversation}, config={"configurable": {"user_id": user_id}})
            self._dump()
            log_event("memory_write", ticket_id, thread_id, agent="memory_agent", user_id=user_id, operations=len(ops))
            return len(ops)
        except Exception as e:  # noqa: BLE001
            log_event("memory_error", ticket_id, thread_id, agent="memory_agent", op="remember", error=str(e))
            return 0
