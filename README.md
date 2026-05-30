# 📖 Wikipedia RAG

A fully modular Retrieval-Augmented Generation (RAG) system built on Wikipedia data. Ask any question and get accurate, sourced answers powered by FAISS vector search and Groq's LLaMA 3.3 70B.

---

## 🏗️ Architecture

```
User Query
    ↓
Gradio UI  ──────────────────→  FastAPI (port 8000)
                                      ↓
                          Embed query (sentence-transformers)
                                      ↓
                          FAISS top-k retrieval (local)
                                      ↓
                          Build prompt with context
                                      ↓
                          Groq LLaMA 3.3 70B → answer
                                      ↓
                    answer + sources ← ─ ─ ─ ─ ─ ─ ─ ─
```

### Components

| Layer | Technology | Purpose |
|---|---|---|
| Data ingestion | `wikipedia-api` | Fetch articles from Wikipedia |
| Chunking | `langchain-text-splitters` | Split articles into searchable chunks |
| Embeddings | `sentence-transformers` (`all-MiniLM-L6-v2`) | Convert text to vectors locally |
| Vector store | `faiss-cpu` | Store and search vectors offline |
| LLM | Groq (`llama-3.3-70b-versatile`) | Generate answers from retrieved context |
| API | `FastAPI` + `uvicorn` | REST endpoints with Swagger UI |
| Frontend | `Gradio` | Chat interface with knowledge base manager |

---

## 📁 Project Structure

```
wikipedia_rag/
├── ingestion/
│   ├── __init__.py
│   ├── fetch_wiki.py       # Fetch articles from Wikipedia API
│   ├── chunk.py            # Split articles into chunks
│   └── embed_index.py      # Embed chunks and build FAISS index
├── api/
│   ├── __init__.py
│   ├── main.py             # FastAPI app and endpoints
│   ├── retriever.py        # FAISS query logic
│   └── llm.py              # Groq streaming LLM calls
├── frontend/
│   └── app.py              # Gradio chat UI
├── data/                   # Auto-generated (gitignored)
│   ├── articles.json       # Raw Wikipedia articles
│   ├── chunks.json         # Chunked text
│   ├── index.faiss         # FAISS vector index
│   └── metadata.json       # Chunk metadata (title, url, text)
├── .env                    # API keys (never commit)
├── .gitignore
└── requirements.txt
```

---

## ⚙️ Setup

### Prerequisites

- Python 3.10+
- A free [Groq API key](https://console.groq.com) (no credit card required)

### 1. Clone and create virtual environment

```bash
git clone <your-repo-url>
cd wikipedia_rag

python -m venv venv

# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your-groq-key-here
```

Get your free key at [console.groq.com](https://console.groq.com).

---

## 🚀 Running the App

You need **two terminals** running simultaneously, both with the virtual environment activated.

**Terminal 1 — Start the FastAPI backend:**

```bash
uvicorn api.main:app --reload
```

API will be available at `http://127.0.0.1:8000`
Swagger UI at `http://127.0.0.1:8000/docs`

**Terminal 2 — Start the Gradio frontend:**

```bash
python frontend/app.py
```

UI will be available at `http://127.0.0.1:7860`

---

## 🖥️ Usage

### Via Gradio UI (recommended)

1. Open `http://127.0.0.1:7860`
2. Go to the **🔍 Manage Knowledge Base** tab
3. Type Wikipedia topics separated by commas:
   ```
   Artificial intelligence, Quantum computing, DNA
   ```
4. Click **Load Topics** and wait for indexing to complete
5. Switch to the **💬 Chat** tab
6. Ask any question about the loaded topics

### Via Swagger UI (API testing)

Open `http://127.0.0.1:8000/docs` to interact with the API directly.

#### `POST /ingest`

Load Wikipedia topics into the knowledge base:

```json
{
  "topics": ["Machine learning", "Neural network", "Deep learning"]
}
```

Response:
```json
{
  "status": "success",
  "articles": 3,
  "chunks": 524,
  "topics": ["Machine learning", "Neural network", "Deep learning"]
}
```

#### `POST /query`

Ask a question against the loaded knowledge base:

```json
{
  "query": "How do neural networks learn?",
  "top_k": 5
}
```

Response:
```json
{
  "answer": "Neural networks learn by adjusting weights through backpropagation...",
  "sources": [
    {
      "title": "Neural network",
      "url": "https://en.wikipedia.org/wiki/Neural_network",
      "score": 0.43
    }
  ]
}
```

#### `POST /query/stream`

Same as `/query` but streams the answer token by token. Returns `text/plain` with sources prepended.

---

## 🔧 Configuration

### Changing the embedding model

In `ingestion/embed_index.py` and `api/retriever.py`, change:

```python
MODEL_NAME = "all-MiniLM-L6-v2"
```

Other good options:
- `all-mpnet-base-v2` — higher quality, slower
- `paraphrase-multilingual-MiniLM-L12-v2` — multilingual support

### Changing the LLM

In `api/llm.py`, change:

```python
model="llama-3.3-70b-versatile"
```

Other Groq models:
- `llama-3.1-8b-instant` — faster, lower quality
- `mixtral-8x7b-32768` — longer context window
- `gemma2-9b-it` — lightweight alternative

### Changing chunk size

In `ingestion/chunk.py`:

```python
splitter = RecursiveCharacterTextSplitter(
    chunk_size=512,    # characters per chunk
    chunk_overlap=64   # overlap between chunks
)
```

Larger chunks = more context per retrieval but slower embedding.
Smaller chunks = faster but may lose context.

---

## 📦 Dependencies

```
wikipedia-api==0.6.0
langchain-text-splitters==0.3.8
sentence-transformers==3.4.1
faiss-cpu==1.10.0
groq==0.23.1
fastapi==0.115.12
uvicorn==0.34.2
python-dotenv==1.1.0
httpx==0.28.1
gradio==5.29.1
```

---

## 🧠 How RAG Works (in this project)

**Retrieval-Augmented Generation** combines a retrieval system with a language model:

1. **Ingestion** — Wikipedia articles are fetched, split into ~512 character chunks, and converted into 384-dimensional vectors using a local embedding model. These vectors are stored in a FAISS index on disk.

2. **Retrieval** — When a user asks a question, it is embedded using the same model. FAISS performs a nearest-neighbor search to find the top-k most semantically similar chunks.

3. **Generation** — The retrieved chunks are assembled into a prompt with the user's question and sent to Groq's LLaMA model, which generates a grounded answer using only the provided context.

This approach prevents hallucination by anchoring the LLM to real retrieved content, and makes the system fully transparent via source citations.

---

## 🗺️ Roadmap

- [ ] Persistent chat history across sessions
- [ ] Streaming responses in Gradio UI
- [ ] Support for multiple knowledge bases
- [ ] Docker deployment
- [ ] Add re-ranking step for better retrieval quality
- [ ] Support PDF and custom document uploads

---

## 📄 License

MIT License — free to use, modify, and distribute.
