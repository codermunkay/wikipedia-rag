import json
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"

class Retriever:
    def __init__(self):
        print("Loading FAISS index and metadata...")
        self.index = faiss.read_index("data/index.faiss")
        
        with open("data/metadata.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)
        
        print("Loading embedding model...")
        self.model = SentenceTransformer(MODEL_NAME)
        
        print(f"  ✓ Ready — {self.index.ntotal} vectors loaded")

    def retrieve(self, query: str, top_k: int = 5) -> list[dict]:
        query_vector = self.model.encode([query])
        query_vector = np.array(query_vector).astype("float32")

        distances, indices = self.index.search(query_vector, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            chunk = self.metadata[idx]
            results.append({
                "text": chunk["text"],
                "title": chunk["title"],
                "url": chunk["url"],
                "score": float(dist)
            })

        return results