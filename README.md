# Simple RAG with FastAPI

A tiny Retrieval-Augmented Generation project built for learning. There are no frameworks
like LangChain here: every step is a short Python file you can read in a few minutes.

## What is RAG?

An LLM only knows what it learned during training. It has never seen *your* documents.
RAG fixes that in two phases:

```
INGESTION (once per document)
  document ──► chunker.py ──► embedder.py ──► vector_store.py
               split into     text → vector   save vectors
               small pieces   (384 numbers)   to disk

QUERY (every question)
  question ──► embedder.py ──► vector_store.py ──► generator.py ──► answer
               question →      find the most       paste chunks into
               vector          similar chunks      a prompt, ask Gemini
```

- **R**etrieval: find the chunks most related to the question (`/search`)
- **A**ugmented: add those chunks to the prompt
- **G**eneration: the LLM writes an answer from them (`/ask`)

## Files (read them in this order)

| File | RAG step | What to learn |
|---|---|---|
| `chunker.py` | 1. Chunking | Why we split text, and why chunks overlap |
| `embedder.py` | 2. Embedding | Text → vector; similar meaning → similar vectors |
| `vector_store.py` | 3. Store + search | Cosine similarity, top-k search (a vector DB, by hand) |
| `generator.py` | 4. Generation (Google Gemini) | Building the prompt, grounding the LLM in context |
| `main.py` | Putting it together | The FastAPI endpoints |
| `documents/` | Sample data | Facts about a made-up company, which the LLM can't already know |

## Cost

Everything is free:
- The embedding model runs locally on your computer.
- Answers use Gemini's free tier. It has daily and per-minute limits (see
  https://aistudio.google.com/rate-limit), and Google may use free-tier
  prompts to improve its products, so don't send private documents.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Put your free key (https://aistudio.google.com/apikey) in the .env file:
#   GEMINI_API_KEY=your-key-here
# (needed only for /ask)

uvicorn main:app --reload
```

Open **http://127.0.0.1:8000/docs** to try every endpoint in the browser.

## Try it

```bash
# 1. Load the sample documents
curl -X POST localhost:8000/documents/load-folder

# 2. Retrieval only: see which chunks match and their similarity scores
curl -X POST localhost:8000/search -H "Content-Type: application/json" \
  -d '{"question": "How many holidays do I get?"}'

# 3. Full RAG: Gemini answers using the retrieved chunks
curl -X POST localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How many holidays do I get?"}'

# Add your own text
curl -X POST localhost:8000/documents -H "Content-Type: application/json" \
  -d '{"text": "Our parking lot has 12 spaces.", "source": "parking"}'

# What is stored? / Start over
curl localhost:8000/documents
curl -X DELETE localhost:8000/documents
```

## Experiments to learn from

1. **Synonyms work.** Search for "holidays" and you'll find the "vacation" chunk. Embeddings
   match meaning, not exact words. That is the big difference from keyword search.
2. **Look at the scores.** Ask something unrelated ("What is the capital of Japan?") and
   see how low the scores are. Production systems often drop results below a threshold.
3. **Ask something that isn't in the documents.** Gemini should say it doesn't know.
   That behaviour comes from the system prompt in `generator.py`.
4. **Change `CHUNK_SIZE`** in `chunker.py` (try 20, then 300). Clear the store, reload,
   and compare the `/search` results. Small chunks are precise but lose context.
   Big chunks keep context but blur the meaning.
5. **Change `top_k`** in the request. More chunks give the model more context, but also
   more noise and higher cost.
6. **Read `prompt_sent_to_llm`** in the `/ask` response. That exact text is everything
   Gemini sees. RAG is "just" building this prompt well.

## Where to go next

- Replace `vector_store.py` with a real vector DB (Chroma, Qdrant, pgvector)
- Smarter chunking (split by paragraph or sentence, not word count)
- Hybrid search (keywords + vectors) and re-ranking
- PDF upload support
- An evaluation set of questions with known answers to measure quality
