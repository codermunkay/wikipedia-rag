import gradio as gr
import httpx

API_URL = "http://127.0.0.1:8000"

# ── Ingestion ──────────────────────────────────────────────────────────────

def ingest_topics(topics_text: str):
    topics = [t.strip() for t in topics_text.split(",") if t.strip()]
    if not topics:
        return "⚠️ Please enter at least one topic."

    yield f"⏳ Fetching & indexing {len(topics)} topic(s): {', '.join(topics)}..."

    try:
        with httpx.Client(timeout=120) as client:
            response = client.post(
                f"{API_URL}/ingest",
                json={"topics": topics}
            )
            data = response.json()

        if data.get("status") == "success":
            lines = [
                f"✅ Done!",
                f"📄 Articles loaded: **{data['articles']}**",
                f"🧩 Chunks created: **{data['chunks']}**",
                f"📚 Topics indexed: {', '.join(data['topics'])}",
                f"\nYou can now go to the **Chat** tab and ask questions!"
            ]
            yield "\n".join(lines)
        else:
            yield f"❌ Error: {data.get('message', 'Unknown error')}"

    except Exception as e:
        yield f"❌ Could not reach API: {str(e)}"

# ── Chat ───────────────────────────────────────────────────────────────────

def chat(message, history):
    try:
        with httpx.Client(timeout=30) as client:
            response = client.post(
                f"{API_URL}/query",
                json={"query": message, "top_k": 5}
            )
            data = response.json()

        if "error" in data:
            return f"⚠️ {data['error']}"

        answer = data["answer"]
        sources = data["sources"]

        unique_sources = {s["url"]: s["title"] for s in sources}
        source_text = "\n".join([
            f"• [{title}]({url})"
            for url, title in unique_sources.items()
        ])

        return f"{answer}\n\n**Sources:**\n{source_text}"

    except Exception as e:
        return f"❌ Could not reach API: {str(e)}"

# ── UI ─────────────────────────────────────────────────────────────────────

with gr.Blocks(title="Wikipedia RAG") as demo:
    gr.Markdown("# 📖 Wikipedia RAG")
    gr.Markdown("Search any Wikipedia topics, build a knowledge base, then chat with it.")

    with gr.Tabs():
        with gr.Tab("🔍 Manage Knowledge Base"):
            gr.Markdown("Enter Wikipedia topics separated by commas. The system will fetch, chunk, and index them.")
            topics_input = gr.Textbox(
                label="Topics",
                placeholder="e.g. Artificial intelligence, Quantum computing, DNA",
                lines=2
            )
            ingest_btn = gr.Button("Load Topics", variant="primary")
            ingest_output = gr.Markdown()

            ingest_btn.click(
                fn=ingest_topics,
                inputs=topics_input,
                outputs=ingest_output
            )

        with gr.Tab("💬 Chat"):
            gr.ChatInterface(
                fn=chat,
                examples=[
                    "What is machine learning?",
                    "How do neural networks work?",
                    "What is natural language processing?",
                ],
                type="messages"
            )

if __name__ == "__main__":
    demo.launch()