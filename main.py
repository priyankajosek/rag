"""
The FastAPI app — ties all the RAG steps together.

INGESTION (do once per document):
    text -> chunker -> embedder -> vector_store

QUERY (every question):
    question -> embedder -> vector_store.search -> generator -> answer

Run:   uvicorn main:app --reload
Open:  http://127.0.0.1:8000/docs   (interactive API page)
"""

import os

from dotenv import load_dotenv

load_dotenv()   # reads the .env file and puts GEMINI_API_KEY into os.environ

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from chunker import split_into_chunks
from embedder import embed
from generator import build_prompt, generate_answer
from vector_store import VectorStore

app = FastAPI(title="Simple RAG")
store = VectorStore()

DOCUMENTS_FOLDER = "documents"


# ---------- Request bodies ----------

class AddDocumentRequest(BaseModel):
    text: str
    source: str = "manual"


class QuestionRequest(BaseModel):
    question: str
    top_k: int = 3


# ---------- Ingestion ----------

def ingest(text: str, source: str) -> int:
    """Chunk -> embed -> store. Returns how many chunks were added."""
    chunks = split_into_chunks(text)
    vectors = embed(chunks)
    store.add(chunks, vectors, source)
    return len(chunks)


@app.post("/documents")
def add_document(req: AddDocumentRequest):
    """Add a piece of text to the knowledge base."""
    count = ingest(req.text, req.source)
    return {"source": req.source, "chunks_added": count}


@app.post("/documents/load-folder")
def load_folder():
    """Add every .txt file in the documents/ folder."""
    results = {}
    for filename in sorted(os.listdir(DOCUMENTS_FOLDER)):
        if filename.endswith(".txt"):
            with open(os.path.join(DOCUMENTS_FOLDER, filename)) as f:
                results[filename] = ingest(f.read(), filename)
    return {"chunks_added_per_file": results}


@app.get("/documents")
def stats():
    """See what is in the knowledge base."""
    return {"total_chunks": store.count(), "sources": store.sources()}


@app.delete("/documents")
def clear_documents():
    """Empty the knowledge base."""
    store.clear()
    return {"message": "Knowledge base cleared"}


# ---------- Query ----------

def retrieve(question: str, top_k: int) -> list[dict]:
    """Embed the question and find the most similar chunks."""
    if store.count() == 0:
        raise HTTPException(400, "Knowledge base is empty. Add documents first.")
    question_vector = embed([question])[0]
    return store.search(question_vector, top_k)


@app.post("/search")
def search(req: QuestionRequest):
    """RETRIEVAL ONLY (no LLM). Great for learning: see which chunks match and their scores."""
    chunks = retrieve(req.question, req.top_k)
    return {"question": req.question, "results": chunks}


@app.post("/ask")
def ask(req: QuestionRequest):
    """FULL RAG: retrieve relevant chunks, then let Gemini answer from them."""
    if not os.environ.get("GEMINI_API_KEY"):
        raise HTTPException(500, "Set GEMINI_API_KEY before using /ask (try /search, it works without a key).")
    chunks = retrieve(req.question, req.top_k)
    answer = generate_answer(req.question, chunks)
    return {
        "question": req.question,
        "answer": answer,
        "sources": chunks,                               # what the LLM was shown
        "prompt_sent_to_llm": build_prompt(req.question, chunks),  # see the exact prompt
    }
