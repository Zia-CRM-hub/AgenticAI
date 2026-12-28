"""Knowledge retrieval (RAG) over the Knowledge table: embeddings + cosine similarity.

How RAG works here (see design doc): articles are embedded once (notebook 02) and stored as JSON in
Knowledge.embedding. At query time the query is embedded, scored against all article vectors with cosine
similarity, and the top-k articles with their scores are returned. The score drives the escalation decision.
"""
import json
from typing import Dict, List, Optional

import numpy as np
from langchain_core.tools import tool

from agentic.config import get_embeddings
from data.models.udahub import Knowledge, get_session_factory


class KnowledgeBase:
    def __init__(self, account_id: str = "cultpass"):
        self.account_id = account_id
        self._emb = get_embeddings()
        self._load()

    def _load(self):
        S = get_session_factory()
        with S() as s:
            rows = s.query(Knowledge).filter(Knowledge.account_id == self.account_id).all()
        self.articles = [{"id": r.id, "title": r.title, "content": r.content, "tags": r.tags} for r in rows]
        self.matrix = np.array([json.loads(r.embedding) for r in rows], dtype=float) if rows else np.zeros((0, 1))
        if len(self.matrix):
            self.matrix /= np.linalg.norm(self.matrix, axis=1, keepdims=True)

    def search(self, query: str, k: int = 3) -> List[Dict]:
        if not len(self.matrix):
            return []
        q = np.array(self._emb.embed_query(query), dtype=float)
        q /= np.linalg.norm(q)
        scores = self.matrix @ q
        top = np.argsort(-scores)[:k]
        return [{**self.articles[i], "score": round(float(scores[i]), 3)} for i in top]


_kb: Optional[KnowledgeBase] = None


def get_kb() -> KnowledgeBase:
    global _kb
    if _kb is None:
        _kb = KnowledgeBase()
    return _kb


@tool
def search_knowledge_base(query: str) -> dict:
    """Search the CultPass support knowledge base. Returns the top articles with similarity scores (0-1).
    Use for policies, how-to steps and general product questions."""
    try:
        return {"query": query, "results": [{"id": h["id"], "title": h["title"], "content": h["content"],
                                             "score": h["score"]} for h in get_kb().search(query, 3)]}
    except Exception as e:  # noqa: BLE001
        return {"error": f"knowledge search failed: {e}", "results": []}
