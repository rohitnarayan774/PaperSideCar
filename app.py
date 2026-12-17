"""
app.py — Gradio web interface for PaperSidecar

WHAT THIS DOES:
    Launches a browser-based chat UI where you can ask questions
    about your indexed papers. Answers stream in real-time from
    the LLM server.

USAGE:
    python app.py --server http://YOUR_DEVICE_IP:8080
    python app.py --server http://YOUR_DEVICE_IP:8080 --collection mypapers
"""

import argparse
import gradio as gr
from papersidecar.embed import Embedder
from papersidecar.store import VectorStore
from papersidecar.generate import stream_from_llm
from papersidecar.ask import PROMPT_TEMPLATE, build_context


def create_app(server_url: str, collection: str = "papers",
               top_k: int = 5):
    """Build and return the Gradio app."""

    # Load once at startup
    embedder = Embedder()
    store = VectorStore()

    def respond(message, history):
        """Handle a user message — search, build prompt, stream."""

        # Search for relevant chunks
        results = store.search(collection, message, embedder,
                               top_k=top_k)

        if not results:
            yield "No relevant passages found. Have you indexed your papers?"
            return

        # Build prompt with context
        context = build_context(results)
        prompt = PROMPT_TEMPLATE.format(
            context=context, question=message
        )

        # Stream answer from LLM
        answer = ""
        for token in stream_from_llm(server_url, prompt):
            answer += token
            yield answer

        # Append sources
        sources = []
        seen = set()
        for r in results:
            pid = r["metadata"].get("paper_id", "unknown")
            if pid not in seen:
                seen.add(pid)
                title = r["metadata"].get("title", pid)
                page = r["metadata"].get("page", "?")
                sources.append(f"- {title} (p.{page})")

        source_text = "\n".join(sources)
        yield f"{answer}\n\n📚 **Sources:**\n{source_text}"

    # Build the interface
    demo = gr.ChatInterface(
        fn=respond,
        title="📚 PaperSidecar — Research Paper Assistant",
        description=(
            f"Ask questions about your indexed papers. "
            f"Collection: **{collection}** | "
            f"LLM server: **{server_url}**"
        ),
        examples=[
            "What methods were used in the studies?",
            "Summarize the key findings across all papers",
            "What are the main limitations discussed?",
            "Compare the experimental approaches used",
        ],
    )

    return demo


def main():
    parser = argparse.ArgumentParser(
        description="PaperSidecar Web Interface"
    )
    parser.add_argument("--server", required=True,
                        help="LLM server URL (e.g. http://192.168.1.10:8080)")
    parser.add_argument("--collection", default="papers",
                        help="ChromaDB collection to search (default: papers)")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of chunks to retrieve (default: 5)")
    parser.add_argument("--port", type=int, default=7860,
                        help="Gradio port (default: 7860)")

    args = parser.parse_args()

    print(f"\nStarting PaperSidecar web interface...")
    print(f"  LLM server: {args.server}")
    print(f"  Collection: {args.collection}")
    print(f"  Top-K: {args.top_k}")

    demo = create_app(args.server, args.collection, args.top_k)
    demo.launch(server_port=args.port, share=False)


if __name__ == "__main__":
    main()
