"""The three agent tools: retrieve_game, evaluate_retrieval, game_web_search."""
import json
import os
from typing import Dict, List

from .config import CHAT_MODEL, get_openai_client


def retrieve_game(store, query: str, n_results: int = 3) -> List[Dict]:
    """Tool 1 - semantic search over the local vector database of 15 games.

    Args:
        query: natural-language question or keywords about a game.
        n_results: number of passages to return.
    Returns: list of hits with title, document, metadata and similarity (0-1).
    """
    return store.search(query, n_results=n_results)


EVALUATOR_PROMPT = """You are a strict retrieval evaluator for a video-game assistant.
Given a user question and passages retrieved from a local database, decide whether the passages contain
enough information to answer the question fully and correctly.
Rules:
- The passage must be about the game the question asks about. A different game is NOT sufficient.
- Questions about current events, upcoming/unreleased projects, or facts not present in the passages are NOT sufficient.
- If the question does not name or clearly identify any specific game or company (for example it only says "it",
  "that game" or "the sequel"), it cannot be answered: set "sufficient" to false, "confidence" to 0 and
  "needs_clarification" to true. Never answer about a game the user did not mention.
"confidence" is how well the passages answer the question: 1.0 = fully and explicitly answered, 0.0 = not answered at all.
Return ONLY JSON: {"sufficient": true|false, "confidence": <number 0-1>, "needs_clarification": true|false,
"reason": "<one sentence>"}"""


def evaluate_retrieval(question: str, hits: List[Dict]) -> Dict:
    """Tool 2 - LLM-as-judge on the retrieved passages.

    Returns: {"sufficient": bool, "confidence": float 0-1, "confidence_label": High|Medium|Low,
              "needs_clarification": bool, "reason": str}
    """
    if not hits:
        return {"sufficient": False, "confidence": 0.0, "confidence_label": "Low", "needs_clarification": False,
                "reason": "Nothing was retrieved."}
    passages = "\n".join(f"[{i + 1}] (similarity {h['similarity']}) {h['document']}" for i, h in enumerate(hits))
    resp = get_openai_client().chat.completions.create(
        model=CHAT_MODEL, temperature=0, response_format={"type": "json_object"},
        messages=[{"role": "system", "content": EVALUATOR_PROMPT},
                  {"role": "user", "content": f"Question: {question}\n\nRetrieved passages:\n{passages}"}],
    )
    out = json.loads(resp.choices[0].message.content)
    confidence = max(0.0, min(1.0, float(out.get("confidence", 0))))
    out["confidence"] = confidence
    out["needs_clarification"] = bool(out.get("needs_clarification"))
    out["sufficient"] = bool(out.get("sufficient")) and confidence >= 0.6 and not out["needs_clarification"]
    out["confidence_label"] = "High" if confidence >= 0.8 else "Medium" if confidence >= 0.6 else "Low"
    return out


def game_web_search(query: str, max_results: int = 3) -> Dict:
    """Tool 3 - fall back to the web (Tavily) when the local dataset is not enough.

    Returns: {"ok": bool, "results": [{"title", "url", "content"}], "error": str | None}
    """
    key = os.getenv("TAVILY_API_KEY")
    if not key:
        return {"ok": False, "results": [], "error": "TAVILY_API_KEY is not set, web search is unavailable."}
    try:
        from tavily import TavilyClient
        resp = TavilyClient(api_key=key).search(query=query, max_results=max_results, search_depth="basic")
        results = [{"title": r.get("title", ""), "url": r.get("url", ""), "content": r.get("content", "")}
                   for r in resp.get("results", [])]
        return {"ok": bool(results), "results": results, "error": None if results else "No web results."}
    except Exception as e:  # network error, quota, invalid key ...
        return {"ok": False, "results": [], "error": f"Web search failed: {e}"}
