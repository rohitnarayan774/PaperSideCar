"""
store.py — ChromaDB vector store wrapper

WHAT THIS DOES:
    Stores and searches text chunks using ChromaDB, a lightweight
    vector database. Each chunk is stored with its embedding vector
    and metadata, so we can find the most relevant passages for
    any question.

WHY CHROMADB:
    - File-based: no server to run, data lives in a folder
    - Persistent: survives restarts
    - Supports metadata filtering (by section, paper, etc.)
    - Good enough for thousands of papers

COLLECTIONS:
    ChromaDB organizes data into 'collections' (like tables).
    You might have one collection per project or topic.
"""

import chromadb
from pathlib import Path


# Where the database files live
DEFAULT_DB_PATH = "data/chroma"


class VectorStore:
    """
    Manages chunk storage and similarity search.

    Usage:
        store = VectorStore()
        store.add_chunks("papers", chunks, embedder)
        results = store.search("papers", "my question", embedder)
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        """
        Connect to (or create) a ChromaDB database.

        Parameters:
            db_path: folder where ChromaDB stores its files
        """
        Path(db_path).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=db_path)
        print(f"ChromaDB ready at: {db_path}")

    def add_chunks(self, collection_name: str,
                   chunks: list[dict],
                   embedder) -> int:
        """
        Store chunks in a collection.

        Uses upsert — if a chunk ID already exists, it gets
        updated instead of duplicated.

        Parameters:
            collection_name: name of the collection
            chunks:          list of chunk dicts from chunk.py
            embedder:        Embedder instance for vectorizing

        Returns:
            Number of chunks stored
        """
        collection = self.client.get_or_create_collection(
            name=collection_name
        )

        # Prepare batch data
        texts = [c["text"] for c in chunks]
        ids = [
            f"{c['paper_id']}_{i}" for i, c in enumerate(chunks)
        ]
        metadatas = [c["metadata"] for c in chunks]

        # Embed all texts at once (faster than one by one)
        print(f"Embedding {len(texts)} chunks...")
        embeddings = embedder.embed_many(texts)

        # Upsert into ChromaDB
        collection.upsert(
            ids=ids,
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"Stored {len(chunks)} chunks in '{collection_name}'")
        return len(chunks)

    def search(self, collection_name: str, query: str,
               embedder, top_k: int = 5,
               where: dict = None) -> list[dict]:
        """
        Find the most relevant chunks for a question.

        Parameters:
            collection_name: which collection to search
            query:           the question text
            embedder:        Embedder instance
            top_k:           how many results (default 5)
            where:           optional metadata filter dict
                             e.g. {"section": "Methods"}

        Returns:
            List of result dicts with 'text', 'metadata',
            and 'distance' keys, sorted by relevance
        """
        collection = self.client.get_or_create_collection(
            name=collection_name
        )

        query_embedding = embedder.embed(query)

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where

        results = collection.query(**kwargs)

        # Flatten ChromaDB's nested format
        output = []
        for i in range(len(results["ids"][0])):
            output.append({
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            })

        return output

    def delete_paper(self, collection_name: str,
                     paper_id: str) -> None:
        """
        Remove all chunks from a specific paper.

        Useful when re-indexing a paper or cleaning up.
        """
        collection = self.client.get_or_create_collection(
            name=collection_name
        )
        # Get all chunk IDs for this paper
        results = collection.get(
            where={"paper_id": paper_id}
        )
        if results["ids"]:
            collection.delete(ids=results["ids"])
            print(f"Deleted {len(results['ids'])} chunks "
                  f"from paper '{paper_id}'")
        else:
            print(f"No chunks found for paper '{paper_id}'")

    def list_papers(self, collection_name: str) -> list[str]:
        """List all unique paper IDs in a collection."""
        collection = self.client.get_or_create_collection(
            name=collection_name
        )
        results = collection.get()
        paper_ids = set()
        for meta in results["metadatas"]:
            if "paper_id" in meta:
                paper_ids.add(meta["paper_id"])
        return sorted(paper_ids)
