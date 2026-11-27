"""
STEP 4 — GENERATION (the "G" in RAG)

We now have the few chunks most related to the question.
We paste them into a prompt and ask an LLM (Google Gemini) to answer
USING ONLY THAT CONTEXT.

This is the whole trick of RAG: the LLM never saw your documents during
training, so we hand it the relevant pieces at question time.

Needs a free API key from https://aistudio.google.com/apikey
    export GEMINI_API_KEY="..."
"""

from google import genai

MODEL = "gemini-3.5-flash-lite"   # available on Gemini's free tier

SYSTEM_PROMPT = """You answer questions using ONLY the context provided.
If the answer is not in the context, say "I don't know based on the provided documents."
Mention which source(s) you used."""


def build_prompt(question: str, chunks: list[dict]) -> str:
    """Put the retrieved chunks and the question together into one prompt."""
    context = ""
    for i, chunk in enumerate(chunks, start=1):
        context += f"[{i}] (source: {chunk['source']})\n{chunk['text']}\n\n"

    return f"Context:\n{context}\nQuestion: {question}"


def generate_answer(question: str, chunks: list[dict]) -> str:
    prompt = build_prompt(question, chunks)

    client = genai.Client()   # reads GEMINI_API_KEY from the environment
    interaction = client.interactions.create(
        model=MODEL,
        system_instruction=SYSTEM_PROMPT,
        input=prompt,
    )

    return interaction.output_text
