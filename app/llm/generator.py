import httpx

from app.core.logger import logger

OLLAMA_URL = "http://localhost:11434/api/generate"
GENERATION_MODEL = "llama3.2"


def build_prompt(query: str, chunks: list[dict]) -> str:
    context = "\n\n---\n\n".join(
        f"[Chunk {i + 1}]\n{chunk['content']}"
        for i, chunk in enumerate(chunks)
    )

    return f"""You are a helpful assistant. Answer the question using ONLY the context provided below.
If the answer cannot be found in the context, say "I don't have enough information to answer that."

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""


def generate_answer(query: str, chunks: list[dict]) -> str:
    """
    Generate an answer using Llama 3.2 via Ollama given the query and retrieved chunks.
    """
    prompt = build_prompt(query, chunks)

    response = httpx.post(
        OLLAMA_URL,
        json={
            "model": GENERATION_MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 1024,
            },
        },
        timeout=60.0,
    )
    response.raise_for_status()

    answer = response.json()["response"].strip()
    logger.info(f"Answer generated: {len(answer)} characters")
    return answer
