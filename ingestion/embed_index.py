import json
import os
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

def load_chunks(path: str = "data/chunks.json") -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_index(chunks: list[dict]):
    print(f"Loading embedding model: {MODEL_NAME}...")
    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    print(f"Embedding {len(texts)} chunks... (this may take a minute)")
    embeddings = model.encode(texts, show_progress_bar=True, batch_size=64)
    embeddings = np.array(embeddings).astype("float32")

    print("Building FAISS index...")
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)

    os.makedirs("data", exist_ok=True)
    faiss.write_index(index, "data/index.faiss")
    print(f"  ✓ FAISS index saved → data/index.faiss")

    metadata = [
        {
            "chunk_id": c["chunk_id"],
            "title": c["title"],
            "url": c["url"],
            "text": c["text"]
        }
        for c in chunks
    ]
    with open("data/metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    print(f"  ✓ Metadata saved     → data/metadata.json")

    print(f"\nIndex contains {index.ntotal} vectors of dimension {dimension}")

if __name__ == "__main__":
    chunks = load_chunks()
    build_index(chunks)
    print("\nDone! Ready for querying.")