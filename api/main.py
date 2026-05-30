from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from api.retriever import Retriever
from api.llm import stream_answer
from ingestion.fetch_wiki import fetch_multiple
from ingestion.chunk import chunk_articles
from ingestion.embed_index import build_index
import json, os

app = FastAPI(
    title="Wikipedia RAG API",
    description="Ask questions answered from Wikipedia using FAISS + Groq",
    version="1.0.0"
)

retriever = None

def load_retriever():
    global retriever
    retriever = Retriever()

if os.path.exists("data/index.faiss"):
    load_retriever()

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5

class IngestRequest(BaseModel):
    topics: list[str]

@app.get("/")
def root():
    return {"status": "running", "docs": "/docs"}

@app.post("/ingest")
def ingest(request: IngestRequest):
    print(f"Ingesting topics: {request.topics}")

    articles = fetch_multiple(request.topics)
    if not articles:
        return {"status": "error", "message": "No articles found"}

    chunks = chunk_articles(articles)

    os.makedirs("data", exist_ok=True)
    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)

    build_index(chunks)
    load_retriever()

    return {
        "status": "success",
        "articles": len(articles),
        "chunks": len(chunks),
        "topics": [a["title"] for a in articles]
    }

@app.post("/query")
def query(request: QueryRequest):
    if retriever is None:
        return {"error": "No index loaded. Please ingest topics first."}

    chunks = retriever.retrieve(request.query, top_k=request.top_k)
    full_answer = "".join(stream_answer(request.query, chunks))

    return {
        "answer": full_answer,
        "sources": [
            {"title": c["title"], "url": c["url"], "score": c["score"]}
            for c in chunks
        ]
    }

@app.post("/query/stream")
def query_stream(request: QueryRequest):
    if retriever is None:
        return {"error": "No index loaded. Please ingest topics first."}

    chunks = retriever.retrieve(request.query, top_k=request.top_k)

    def generate():
        yield f"SOURCES:{[c['url'] for c in chunks]}\n\n"
        for token in stream_answer(request.query, chunks):
            yield token

    return StreamingResponse(generate(), media_type="text/plain")