"""UdaPlay agent: an explicit state machine with session memory.

States:  CONTEXTUALIZE -> RETRIEVE -> EVALUATE -> (WEB_SEARCH if not sufficient) -> ANSWER -> DONE
"""
from dataclasses import dataclass, field
from enum import Enum
from typing import Callable, Dict, List, Optional

from .config import CHAT_MODEL, get_openai_client
from .tools import evaluate_retrieval, game_web_search, retrieve_game


class State(str, Enum):
    CONTEXTUALIZE = "CONTEXTUALIZE"
    RETRIEVE = "RETRIEVE"
    EVALUATE = "EVALUATE"
    WEB_SEARCH = "WEB_SEARCH"
    ANSWER = "ANSWER"
    DONE = "DONE"


@dataclass
class Report:
    question: str
    standalone_question: str
    answer: str
    confidence: str
    confidence_score: float
    used_web: bool
    sources: List[str]
    steps: List[str] = field(default_factory=list)


ANSWER_PROMPT = """You are UdaPlay, a video-game research assistant.
Answer the user's question using ONLY the evidence provided. Be concise and natural (1-4 sentences).
If the evidence does not contain the answer, say so plainly instead of guessing.
Do not invent URLs; the sources are listed separately."""


class UdaPlayAgent:
    def __init__(self, store, tools: Optional[Dict[str, Callable]] = None, verbose: bool = True):
        self.store = store
        self.tools = tools or {"retrieve_game": retrieve_game, "evaluate_retrieval": evaluate_retrieval,
                               "game_web_search": game_web_search}
        self.client = get_openai_client()
        self.verbose = verbose
        self.history: List[Dict[str, str]] = []   # session memory: previous questions and answers

    def _log(self, steps: List[str], msg: str):
        steps.append(msg)
        if self.verbose:
            print(msg)

    def _chat(self, system: str, user: str) -> str:
        r = self.client.chat.completions.create(
            model=CHAT_MODEL, temperature=0,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}])
        return (r.choices[0].message.content or "").strip()

    def _contextualize(self, question: str) -> str:
        """Use session memory to turn a follow-up ("what platform was it on?") into a standalone question."""
        if not self.history:
            return question
        convo = "\n".join(f"User: {h['question']}\nAssistant: {h['answer']}" for h in self.history[-4:])
        return self._chat(
            "Rewrite the user's latest question as a standalone question using the conversation for context "
            "(resolve pronouns like 'it' or 'that game'). If it is already standalone, return it unchanged. "
            "Return only the question.", f"Conversation:\n{convo}\n\nLatest question: {question}")

    def ask(self, question: str) -> Report:
        steps: List[str] = []
        state, q = State.CONTEXTUALIZE, question
        hits, evaluation, web = [], {}, {"ok": False, "results": [], "error": None}
        used_web = False
        self._log(steps, f"\n{'=' * 90}\nQUESTION: {question}\n{'=' * 90}")

        while state != State.DONE:
            if state == State.CONTEXTUALIZE:
                q = self._contextualize(question)
                self._log(steps, f"[1] CONTEXTUALIZE: " + (f"rewritten using session memory -> '{q}'" if q != question
                                                       else "no rewrite needed"))
                state = State.RETRIEVE

            elif state == State.RETRIEVE:
                hits = self.tools["retrieve_game"](self.store, q)
                top = ", ".join(f"{h['title']} ({h['similarity']})" for h in hits)
                self._log(steps, f"[2] RETRIEVE (vector DB): top matches -> {top}")
                state = State.EVALUATE

            elif state == State.EVALUATE:
                evaluation = self.tools["evaluate_retrieval"](q, hits)
                self._log(steps, f"[3] EVALUATE: sufficient={evaluation['sufficient']}, "
                                 f"confidence={evaluation['confidence']:.2f} ({evaluation['confidence_label']}) "
                                 f"- {evaluation['reason']}")
                state = State.ANSWER if evaluation["sufficient"] else State.WEB_SEARCH

            elif state == State.WEB_SEARCH:
                used_web = True
                web = self.tools["game_web_search"](q)
                if web["ok"]:
                    urls = ", ".join(r["url"] for r in web["results"])
                    self._log(steps, f"[4] WEB_SEARCH (Tavily): {len(web['results'])} results -> {urls}")
                else:
                    self._log(steps, f"[4] WEB_SEARCH (Tavily): unavailable - {web['error']}")
                state = State.ANSWER

            elif state == State.ANSWER:
                answer, confidence, score, sources = self._answer(q, hits, evaluation, web, used_web)
                self._log(steps, f"[{5 if used_web else 4}] ANSWER generated ({'web' if used_web else 'local dataset'})")
                state = State.DONE

        report = Report(question, q, answer, confidence, score, used_web, sources, steps)
        self.history.append({"question": question, "answer": answer})   # remember for later turns
        if self.verbose:
            print(format_report(report))
        return report

    def _answer(self, q, hits, evaluation, web, used_web):
        if used_web and web["ok"]:
            evidence = "\n".join(f"[web] {r['title']} ({r['url']}): {r['content']}" for r in web["results"])
            if evaluation.get("sufficient") is False and hits:
                evidence += "\nLocal dataset (low relevance): " + hits[0]["document"]
            sources = [r["url"] for r in web["results"]]
            confidence, score = "Medium", 0.7   # web snippets: reasonable but unverified
        elif used_web:  # fallback needed but unavailable
            return (f"I could not find this in my local dataset of 15 games, and the web search is unavailable "
                    f"({web['error']}). I can't answer this reliably without it.",
                    "Low", 0.0, [])
        else:
            evidence = "\n".join(f"[local] {h['document']}" for h in hits)
            sources = [f"Local dataset: {h['title']}" for h in hits[:1]]
            confidence, score = evaluation["confidence_label"], evaluation["confidence"]
        answer = self._chat(ANSWER_PROMPT, f"Question: {q}\n\nEvidence:\n{evidence}")
        return answer, confidence, score, sources


def format_report(r: Report) -> str:
    sources = "\n".join(f"  - {s}" for s in r.sources) or "  - (none)"
    return (f"\n--- UdaPlay Report ---\n"
            f"Question  : {r.question}\n"
            f"Answer    : {r.answer}\n"
            f"Confidence: {r.confidence} ({r.confidence_score:.2f})\n"
            f"Origin    : {'Web search (Tavily)' if r.used_web else 'Local vector database'}\n"
            f"Sources   :\n{sources}\n")
