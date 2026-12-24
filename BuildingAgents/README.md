# BuildingAgents: UdaPlay (video-game research agent)

Two-tier retrieval: RAG over a local dataset of 15 games (ChromaDB), then Tavily web search when the local results are not good enough. Stateful agent (state machine + session memory) with cited, confidence-rated answers.

- `Udaplay_01_starter_project.ipynb` - Part 1: build the persistent vector DB (`chromadb/`, collection `udaplay`) and test semantic search.
- `Udaplay_02_starter_project.ipynb` - Part 2: the agent (retrieve_game, evaluate_retrieval, game_web_search) run on example queries.
- `lib/` - `config.py`, `vector_store.py` (VectorStoreManager), `tools.py`, `agent.py` (state machine + report). Both notebooks import from it.
- `data/games.json` - the 15-game dataset (written for this project).
- `test_web_fallback.py` + `outputs/web_fallback_mock_test.txt` - checks the web-fallback path with a mock search tool.

## Run
1. `pip install -r requirements.txt`
2. Create `.env` from `.env.example` (OPENAI_API_KEY, OPENAI_BASE_URL, TAVILY_API_KEY).
3. Run both notebooks from this folder, Part 1 first. Delete `.env` before submitting.
