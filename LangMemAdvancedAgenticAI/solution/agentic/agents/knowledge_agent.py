"""Knowledge (resolver) agent: RAG answer grounded ONLY in retrieved articles, with confidence scoring."""
from typing import Dict, List

from agentic.config import MIN_CONFIDENCE, MIN_RETRIEVAL_SCORE, get_llm
from agentic.schemas import ResolverOutput
from agentic.tools.kb_tools import get_kb

PROMPT = """You are the Knowledge agent of CultPass customer support. Answer the customer's question using ONLY the
knowledge-base articles below. Do not use outside knowledge and do not invent policies, prices or steps.
If the articles do not contain the answer, set can_answer=false and leave answer empty.
Write a friendly, concise reply; address the customer by first name if known; use remembered preferences if relevant.
Set confidence from 0 to 1 for how completely the articles answer the question.

Customer: {name} (plan: {tier})
Remembered about this customer: {memories}
Conversation so far:
{history}

ARTICLES:
{articles}

Customer question: {question}"""


class KnowledgeAgent:
    name = "knowledge_agent"

    def __init__(self):
        self.llm = get_llm().with_structured_output(ResolverOutput)

    def retrieval_query(self, question: str, prior_user_msgs: List[str]) -> str:
        # short follow-ups ("and the refund?") are enriched with the previous customer message
        return question if len(question.split()) > 6 or not prior_user_msgs else f"{prior_user_msgs[-1]} {question}"

    def run(self, question: str, prior_user_msgs: List[str], history: str, profile: Dict, memories: List[str]) -> Dict:
        hits = get_kb().search(self.retrieval_query(question, prior_user_msgs), k=3)
        top = hits[0]["score"] if hits else 0.0
        out = {"hits": [{"id": h["id"], "title": h["title"], "score": h["score"]} for h in hits], "top_score": top}
        if top < MIN_RETRIEVAL_SCORE:      # nothing relevant: do not even ask the LLM to answer
            return {**out, "can_answer": False, "answer": "", "confidence": round(top, 2), "article_ids": [],
                    "decision": "escalate", "why": f"top retrieval score {top} < {MIN_RETRIEVAL_SCORE}"}
        arts = "\n\n".join(f"[{h['id']}] {h['title']} (similarity {h['score']})\n{h['content']}" for h in hits)
        r = self.llm.invoke(PROMPT.format(name=profile.get("name", "customer"), tier=profile.get("tier"),
                                          memories="; ".join(memories) or "nothing yet", history=history or "(first message)",
                                          articles=arts, question=question))
        sim_conf = min(1.0, max(0.0, (top - 0.2) / 0.3))
        conf = round(0.7 * r.confidence + 0.3 * sim_conf, 2)           # blend LLM self-assessment with retrieval strength
        ok = r.can_answer and conf >= MIN_CONFIDENCE
        return {**out, "can_answer": r.can_answer, "answer": r.answer, "confidence": conf, "article_ids": r.article_ids,
                "decision": "resolve" if ok else "escalate",
                "why": "answered from articles" if ok else f"can_answer={r.can_answer}, confidence {conf} < {MIN_CONFIDENCE}"}
