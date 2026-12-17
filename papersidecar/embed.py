"""
embed.py — Text embedding wrapper

WHAT THIS DOES:
    Turns text into numerical vectors (embeddings) that capture
    meaning. Similar texts get similar vectors, which is how
    search works — your question becomes a vector, and we find
    the closest chunk vectors.

MODEL:
    Uses all-MiniLM-L6-v2 from sentence-transformers.
    - 384-dimensional vectors
    - Fast and lightweight (~80 MB)
    - Good quality for scientific text

WHY A WRAPPER:
    The sentence-transformers library is powerful but verbose.
    This class gives us two simple methods: embed one text,
    or embed many texts in a batch.
"""

from sentence_transformers import SentenceTransformer


# Default model — good balance of speed and quality
MODEL_NAME = "all-MiniLM-L6-v2"


class Embedder:
    """
    Wrapper around sentence-transformers for easy embedding.

    Usage:
        embedder = Embedder()
        vec = embedder.embed("some text")          # single
        vecs = embedder.embed_many(["a", "b"])      # batch
    """

    def __init__(self, model_name: str = MODEL_NAME):
        """
        Load the embedding model.

        First call downloads the model (~80 MB).
        After that it loads from cache instantly.
        """
        print(f"Loading embedding model: {model_name}")
        self.model = SentenceTransformer(model_name)
        self.dimension = self.model.get_sentence_embedding_dimension()
        print(f"Model ready — {self.dimension}d vectors")

    def embed(self, text: str) -> list[float]:
        """
        Embed a single text string.

        Returns a list of floats (the embedding vector).
        """
        vector = self.model.encode(text)
        return vector.tolist()

    def embed_many(self, texts: list[str],
                   batch_size: int = 64) -> list[list[float]]:
        """
        Embed multiple texts efficiently in batches.

        Parameters:
            texts:      list of strings to embed
            batch_size: how many to process at once (default 64)

        Returns:
            List of embedding vectors (same order as input)
        """
        vectors = self.model.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=len(texts) > 100
        )
        return vectors.tolist()
