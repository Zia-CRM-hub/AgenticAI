"""Central configuration: paths, LLM/embedding factories, thresholds."""
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

ROOT = Path(__file__).resolve().parents[1]      # solution/
load_dotenv(ROOT / ".env")

LOG_FILE = ROOT / "logs" / "events.jsonl"
MEMORY_FILE = ROOT / "data" / "core" / "long_term_memory.json"
CHAT_MODEL = "gpt-4.1-mini"
EMBED_MODEL = "text-embedding-3-small"

# --- decision thresholds (documented in agentic/design/architecture.md) ---
MIN_RETRIEVAL_SCORE = 0.30     # top cosine similarity below this => no relevant article
MIN_CONFIDENCE = 0.60          # combined confidence below this => escalate
ESCALATE_PRIORITY = 8.0        # priority score at/above this + high complexity => straight to a human
MAX_TOOL_ROUNDS = 6


def get_llm(temperature: float = 0.0) -> ChatOpenAI:
    return ChatOpenAI(model=CHAT_MODEL, temperature=temperature,
                      api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))


def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(model=EMBED_MODEL, api_key=os.getenv("OPENAI_API_KEY"),
                            base_url=os.getenv("OPENAI_BASE_URL"))
