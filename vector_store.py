"""
STEP 3 — STORING & SEARCHING (the "vector database")

Real projects use a vector database (Chroma, Qdrant, pgvector, Pinecone...).
Underneath, they all do what this file does, just faster:

  1. Keep a list of (chunk text, its vector, where it came from).
  2. To search: embed the question, compare its vector to every stored
     vector, and return the closest ones.

"Closest" is measured with COSINE SIMILARITY:
  - 1.0  -> pointing the same way (very similar meaning)
  - 0.0  -> unrelated
  - -1.0 -> opposite

We save everything to a JSON file so data survives a server restart.
"""

import json
import os

import numpy as np

STORE_FILE = "vector_store.json"


def cosine_similarity(a: list[float], b: list[float]) -> float:
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


class VectorStore:
    def __init__(self, path: str = STORE_FILE):
        self.path = path
        self.items = []   # each item: {"text": ..., "vector": [...], "source": ...}
        self._load()

    def add(self, texts: list[str], vectors: list[list[float]], source: str):
        for text, vector in zip(texts, vectors):
            self.items.append({"text": text, "vector": vector, "source": source})
        self._save()

    def search(self, query_vector: list[float], top_k: int = 3) -> list[dict]:
        # Score every stored chunk against the question
        scored = []
        for item in self.items:
            score = cosine_similarity(query_vector, item["vector"])
            scored.append({"text": item["text"], "source": item["source"], "score": round(score, 4)})

        # Highest score first, keep the best top_k
        scored.sort(key=lambda x: x["score"], reverse=True)
        return scored[:top_k]

    def clear(self):
        self.items = []
        self._save()

    def count(self) -> int:
        return len(self.items)

    def sources(self) -> list[str]:
        return sorted({item["source"] for item in self.items})

    # --- saving / loading to disk ---

    def _save(self):
        with open(self.path, "w") as f:
            json.dump(self.items, f)

    def _load(self):
        if os.path.exists(self.path):
            with open(self.path) as f:
                self.items = json.load(f)
