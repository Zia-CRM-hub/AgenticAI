"""Reusable manager around a persistent ChromaDB collection of video games."""
import json
from typing import Dict, List

import chromadb

from .config import CHROMA_PATH, COLLECTION_NAME, get_embedding_fn


def game_to_document(game: dict) -> str:
    """Flatten one game record into the text that is embedded (all searchable facts in one passage)."""
    return (
        f"{game['title']} is a {game['genre']} game developed by {game['developer']} and published by "
        f"{game['publisher']}. Platforms: {', '.join(game['platforms'])}. "
        f"Release date: {game['release_date']}. {game['description']}"
    )


class VectorStoreManager:
    def __init__(self, path: str = CHROMA_PATH, collection_name: str = COLLECTION_NAME):
        self.client = chromadb.PersistentClient(path=path)
        self.collection_name = collection_name
        self.embedding_fn = get_embedding_fn()
        self.collection = None

    # ---- Part 1: build -------------------------------------------------------------------
    def create_collection(self, reset: bool = True):
        """Create (or recreate) the collection with cosine distance."""
        if reset:
            try:
                self.client.delete_collection(self.collection_name)
            except Exception:
                pass
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine"},
        )
        return self.collection

    def add_games(self, games: List[dict]) -> int:
        self.collection.upsert(
            ids=[g["id"] for g in games],
            documents=[game_to_document(g) for g in games],
            metadatas=[{
                "title": g["title"], "developer": g["developer"], "publisher": g["publisher"],
                "platforms": ", ".join(g["platforms"]), "release_date": g["release_date"], "genre": g["genre"],
            } for g in games],
        )
        return self.collection.count()

    def load_games_from_json(self, path: str) -> List[dict]:
        with open(path, encoding="utf-8") as f:
            return json.load(f)

    # ---- Part 2: load + query --------------------------------------------------------------
    def load_collection(self):
        """Load the collection built in Part 1 (raises if the path/name do not match)."""
        self.collection = self.client.get_collection(
            name=self.collection_name, embedding_function=self.embedding_fn
        )
        return self.collection

    def search(self, query: str, n_results: int = 3) -> List[Dict]:
        """Semantic search. Each hit has title, document, metadata and a similarity in [0, 1] (1 = identical)."""
        res = self.collection.query(query_texts=[query], n_results=n_results)
        hits = []
        for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
            hits.append({"title": meta["title"], "document": doc, "metadata": meta,
                         "similarity": round(1 - dist, 3)})
        return hits
