"""Environment setup shared by both notebooks (run notebooks from the BuildingAgents folder)."""
import os

from chromadb.utils import embedding_functions
from dotenv import find_dotenv, load_dotenv

CHROMA_PATH = "chromadb"          # Part 1 creates it, Part 2 loads exactly this path ...
COLLECTION_NAME = "udaplay"       # ... and exactly this collection name
CHAT_MODEL = "gpt-4.1-mini"
EMBEDDING_MODEL = "text-embedding-3-small"


def load_environment() -> dict:
    """Load .env and report which variables are set. OpenAI is required; Tavily enables the web fallback."""
    load_dotenv(find_dotenv(), override=True)
    assert os.getenv("OPENAI_API_KEY"), "OPENAI_API_KEY is not set"
    assert os.getenv("OPENAI_BASE_URL"), "OPENAI_BASE_URL is not set"
    status = {"tavily": bool(os.getenv("TAVILY_API_KEY"))}
    if not status["tavily"]:
        print("WARNING: TAVILY_API_KEY is not set - the web-search fallback will be unavailable.")
    return status


def get_embedding_fn():
    """Same embedding function for creating (Part 1) and loading (Part 2) the collection."""
    return embedding_functions.OpenAIEmbeddingFunction(
        api_key_env_var="OPENAI_API_KEY",
        api_base=os.getenv("OPENAI_BASE_URL"),
        model_name=EMBEDDING_MODEL,
    )


def get_openai_client():
    from openai import OpenAI
    return OpenAI(api_key=os.getenv("OPENAI_API_KEY"), base_url=os.getenv("OPENAI_BASE_URL"))
