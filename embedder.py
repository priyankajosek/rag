"""
STEP 2 — EMBEDDING

An embedding model turns text into a list of numbers (a "vector").
Texts with similar MEANING get vectors that point in similar directions,
even if they use different words:

    "How many vacation days do I get?"   ->  [0.12, -0.40, 0.88, ...]
    "Annual leave allowance is 27 days"  ->  [0.10, -0.38, 0.91, ...]   (close!)
    "The office cat is called Biscuit"   ->  [-0.70, 0.22, 0.05, ...]   (far)

We use a small, free model that runs on your own computer:
"all-MiniLM-L6-v2", which turns every text into a vector of 384 numbers.
The first run downloads the model (~90 MB).
"""

from fastembed import TextEmbedding

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Loading the model is slow, so we do it once when the module is imported.
_model = TextEmbedding(MODEL_NAME)


def embed(texts: list[str]) -> list[list[float]]:
    """Turn a list of texts into a list of vectors."""
    vectors = _model.embed(texts)          # gives one numpy array per text
    return [v.tolist() for v in vectors]   # plain Python lists (easy to save as JSON)


if __name__ == "__main__":
    # Try it:  python embedder.py
    v = embed(["Hello world"])[0]
    print(f"Vector length: {len(v)}")
    print(f"First 5 numbers: {v[:5]}")
