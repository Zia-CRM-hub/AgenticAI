"""Offline check of the web-fallback path using a MOCK search tool (no Tavily key needed).
The URL below is a placeholder, not a real source."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib.config import load_environment
from lib.vector_store import VectorStoreManager
from lib.tools import retrieve_game, evaluate_retrieval
from lib.agent import UdaPlayAgent

load_environment()
store = VectorStoreManager(); store.load_collection()

def mock_web_search(query, max_results=3):
    return {"ok": True, "error": None, "results": [{
        "title": "MOCK RESULT", "url": "https://example.com/mock-mortal-kombat-x",
        "content": "Mortal Kombat X is a fighting game developed by NetherRealm Studios and published by "
                   "Warner Bros. Interactive Entertainment. It was released on April 14, 2015."}]}

agent = UdaPlayAgent(store, tools={"retrieve_game": retrieve_game, "evaluate_retrieval": evaluate_retrieval,
                                   "game_web_search": mock_web_search})
agent.ask("Who developed Mortal Kombat X and when was it released?", session_id="test-session")
