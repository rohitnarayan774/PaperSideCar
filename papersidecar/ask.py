"""
ask.py — Main RAG interface

WHAT THIS DOES:
    This is where everything comes together. When you ask a question:
    1. Your question is embedded (embed.py)
    2. The most relevant chunks are found (store.py)
    3. Those chunks become context for the LLM prompt
    4. The LLM generates an answer grounded in your papers (generate.py)

    Also provides an interactive mode for the terminal.
"""

import argparse
from papersidecar.embed import Embedder
from papersidecar.store import VectorStore
from papersidecar.generate import generate


# Default LLM server URL — change to your device's IP
DEFAULT_SERVER = "http://localhost:8080"
DEFAULT_COLLECTION = "papers"

PROMPT_TEMPLATE = """You are a research assistant answering questions based on scientific papers.
Use ONLY the provided context to answer. If the context does not contain enough information, say so.
Cite the paper title and page when possible.

Context:
{context}

Question: {question}

Answer:"""


def build_context(results: list[dict]) -> str:
    """
    Format search results into a context string for the LLM.

    Each result gets a header with paper ID and section,
    followed by the chunk text.
    """
    parts = []
    for i, r in enumerate(results, 1):
        meta = r["metadata"]
        header = f"[Source {i}] "
        if meta.get("title"):
            header += f"{meta['title']}"
        if meta.get("section"):
            header += f" — {meta['section']}"
        if meta.get("page"):
            header += f" (p.{meta['page']})"

        parts.append(f"{header}\n{r['text']}")

    return "\n\n---\n\n".join(parts)


def ask(question: str, server_url: str = DEFAULT_SERVER,
        collection: str = DEFAULT_COLLECTION,
        top_k: int = 5, where: dict = None) -> str:
    """
    Ask a question and get an answer from your papers.

    Parameters:
        question:    your question
        server_url:  LLM server URL
        collection:  ChromaDB collection to search
        top_k:       number of chunks to retrieve
        where:       optional metadata filter

    Returns:
        The LLM's answer as a string
    """
    # Load models
    embedder = Embedder()
    store = VectorStore()

    # Search for relevant chunks
    print(f"\nSearching '{collection}' for: {question}")
    results = store.search(collection, question, embedder,
                           top_k=top_k, where=where)

    if not results:
        return "No relevant passages found. Is the collection indexed?"

    # Build prompt
    context = build_context(results)
    prompt = PROMPT_TEMPLATE.format(
        context=context, question=question
    )

    # Generate answer
    print("\nGenerating answer...\n")
    answer = generate(server_url, prompt)

    # Append sources
    sources = []
    seen = set()
    for r in results:
        pid = r["metadata"].get("paper_id", "unknown")
        if pid not in seen:
            seen.add(pid)
            title = r["metadata"].get("title", pid)
            sources.append(f"  - {title}")

    source_text = "\n".join(sources)
    return f"{answer}\n\nSources:\n{source_text}"


def interactive_mode(server_url: str, collection: str):
    """
    Interactive Q&A loop in the terminal.

    Type questions, get answers. Type 'quit' to exit.
    """
    print(f"\n{'='*50}")
    print("PaperSidecar — Interactive Mode")
    print(f"Collection: {collection}")
    print(f"LLM server: {server_url}")
    print("Type 'quit' to exit")
    print(f"{'='*50}\n")

    embedder = Embedder()
    store = VectorStore()

    while True:
        question = input("\nYour question: ").strip()
        if question.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        if not question:
            continue

        # Search
        results = store.search(collection, question, embedder)
        if not results:
            print("No relevant passages found.")
            continue

        # Generate
        context = build_context(results)
        prompt = PROMPT_TEMPLATE.format(
            context=context, question=question
        )
        print()
        answer = generate(server_url, prompt)

        # Show sources
        seen = set()
        print("\nSources:")
        for r in results:
            pid = r["metadata"].get("paper_id", "unknown")
            if pid not in seen:
                seen.add(pid)
                title = r["metadata"].get("title", pid)
                print(f"  - {title}")


def main():
    parser = argparse.ArgumentParser(
        description="PaperSidecar — Ask questions about your papers"
    )
    parser.add_argument("question", nargs="?",
                        help="Question to ask (omit for interactive mode)")
    parser.add_argument("--server", default=DEFAULT_SERVER,
                        help=f"LLM server URL (default: {DEFAULT_SERVER})")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION,
                        help=f"ChromaDB collection (default: {DEFAULT_COLLECTION})")
    parser.add_argument("--top-k", type=int, default=5,
                        help="Number of chunks to retrieve (default: 5)")
    parser.add_argument("--interactive", action="store_true",
                        help="Start interactive Q&A mode")
    parser.add_argument("--section", type=str, default=None,
                        help="Filter by section (e.g. 'Methods')")

    args = parser.parse_args()

    where = None
    if args.section:
        where = {"section": args.section}

    if args.interactive or args.question is None:
        interactive_mode(args.server, args.collection)
    else:
        answer = ask(args.question, args.server,
                     args.collection, args.top_k, where)
        print(answer)


if __name__ == "__main__":
    main()
