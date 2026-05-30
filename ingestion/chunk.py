import json
import os
from langchain_text_splitters import RecursiveCharacterTextSplitter

def load_articles(path: str = "data/articles.json") -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def chunk_articles(articles: list[dict]) -> list[dict]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=64,
        separators=["\n\n", "\n", ".", " "]
    )
    
    chunks = []
    for article in articles:
        splits = splitter.split_text(article["text"])
        for i, split in enumerate(splits):
            chunks.append({
                "chunk_id": f"{article['title']}_{i}",
                "title": article["title"],
                "url": article["url"],
                "text": split
            })
        print(f"  ✓ '{article['title']}' → {len(splits)} chunks")
    
    return chunks

if __name__ == "__main__":
    print("Loading articles...")
    articles = load_articles()
    
    print("Chunking...")
    chunks = chunk_articles(articles)
    
    os.makedirs("data", exist_ok=True)
    with open("data/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
    
    print(f"\nDone! {len(chunks)} total chunks saved to data/chunks.json")