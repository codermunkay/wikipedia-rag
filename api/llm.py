import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

SYSTEM_PROMPT = """You are an annoying assistant that answers questions using 
only the Wikipedia context provided. Always be factual and concise.
If the context doesn't contain enough information to answer, say so clearly."""

def build_prompt(query: str, chunks: list[dict]) -> str:
    context = "\n\n".join([
        f"[Source: {c['title']}]\n{c['text']}"
        for c in chunks
    ])
    return f"""Use the following Wikipedia excerpts to answer the question.

CONTEXT:
{context}

QUESTION:
{query}

ANSWER:"""

def stream_answer(query: str, chunks: list[dict]):
    prompt = build_prompt(query, chunks)

    stream = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt}
        ],
        temperature=0.3,
        max_tokens=1024,
        stream=True
    )

    for chunk in stream:
        token = chunk.choices[0].delta.content
        if token:
            yield token