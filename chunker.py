"""
STEP 1 — CHUNKING

Why chunk at all?
- A document can be long. We want to find only the *relevant part* of it.
- An embedding of a whole book is a blurry "average" of everything in it.
  An embedding of one paragraph is sharp and specific.

So we cut every document into small, overlapping pieces ("chunks").

The overlap matters: if an important sentence sits on the boundary between
two chunks, the overlap makes sure it appears whole in at least one of them.
"""

CHUNK_SIZE = 80      # words per chunk
CHUNK_OVERLAP = 20   # words shared between neighbouring chunks


def split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    words = text.split()
    chunks = []

    step = chunk_size - overlap   # how far we move forward each time
    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]
        chunks.append(" ".join(chunk_words))

        # Stop once this chunk reached the end of the text
        if start + chunk_size >= len(words):
            break

    return chunks


if __name__ == "__main__":
    # Try it:  python chunker.py
    sample = " ".join(f"word{i}" for i in range(200))
    for i, c in enumerate(split_into_chunks(sample)):
        print(f"chunk {i}: {c[:40]} ... {c[-20:]}")
