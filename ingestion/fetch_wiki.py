import wikipediaapi
import json
import os

wiki = wikipediaapi.Wikipedia(
    language='en',
    user_agent='wikipedia-rag-project/1.0'
)

def fetch_article(topic: str) -> dict:
    page = wiki.page(topic)
    
    if not page.exists():
        print(f"Page '{topic}' not found.")
        return None
    
    return {
        "title": page.title,
        "url": page.fullurl,
        "text": page.text
    }

def fetch_multiple(topics: list[str]) -> list[dict]:
    articles = []
    for topic in topics:
        print(f"Fetching: {topic}...")
        article = fetch_article(topic)
        if article:
            articles.append(article)
            print(f"  ✓ {article['title']} ({len(article['text'])} chars)")
    return articles

if __name__ == "__main__":
    topics = [
        "Artificial intelligence",
        "Machine learning",
        "Neural network",
        "Natural language processing",
        "Large language model",
        "Saeed Akhtar Mirza",
        'Hokum (film)'
    ]
    
    articles = fetch_multiple(topics)
    
    os.makedirs("data", exist_ok=True)
    with open("data/articles.json", "w", encoding="utf-8") as f:
        json.dump(articles, f, indent=2, ensure_ascii=False)
    
    print(f"\nDone! Saved {len(articles)} articles to data/articles.json")