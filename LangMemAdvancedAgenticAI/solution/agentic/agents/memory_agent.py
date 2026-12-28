"""Memory agent: recalls long-term memories before a turn and writes new ones after it (LangMem)."""
from typing import List

from agentic.memory import LongTermMemory


class MemoryAgent:
    name = "memory_agent"

    def __init__(self):
        self.ltm = LongTermMemory()

    def recall(self, user_id: str, query: str) -> List[str]:
        return self.ltm.recall(user_id, query)

    def update(self, user_id: str, transcript: List[dict], ticket_id=None, thread_id=None) -> int:
        return self.ltm.remember(user_id, transcript, ticket_id, thread_id)
