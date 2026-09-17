"""
embedder.py
-----------
STEP 3: Embedding model.

Wraps a HuggingFace sentence-transformers model to turn text into
vectors. We use BAAI/bge-small-en-v1.5 (see config.py for reasoning):
it's specifically trained for retrieval, ranks well for its size on
retrieval benchmarks, and is small/fast enough to run on CPU.

Flow:  list[Chunk]  --(HuggingFaceEmbedder)-->  chunks with .embedding set
       query string --(HuggingFaceEmbedder)-->  query vector
"""

from sentence_transformers import SentenceTransformer

from document import Chunk
from config import config


class HuggingFaceEmbedder:
    """
    Thin wrapper around a sentence-transformers model.

    Important nuance for BGE models: passages/documents are embedded
    as-is, but *queries* should be prefixed with an instruction string
    (config.QUERY_INSTRUCTION) for best retrieval quality. This class
    exposes separate methods for embedding documents vs. queries so
    that distinction is applied automatically and correctly.
    """

    def __init__(self, model_name: str = config.EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

    # ------------------------------------------------------------------
    # Documents / passages
    # ------------------------------------------------------------------
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Embed a raw list of strings (used for document/passage text)."""
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,  # cosine similarity via dot product
            show_progress_bar=len(texts) > 32,
        )
        return embeddings.tolist()

    def embed_chunks(self, chunks: list[Chunk]) -> list[Chunk]:
        """Embed a list of Chunks in place, setting .embedding on each, and return them."""
        if not chunks:
            return chunks

        texts = [c.content for c in chunks]
        embeddings = self.embed_texts(texts)

        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding

        return chunks

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def embed_query(self, query: str) -> list[float]:
        """Embed a user question. Applies the BGE query instruction prefix."""
        instructed_query = f"{config.QUERY_INSTRUCTION}{query}"
        embedding = self.model.encode(
            instructed_query,
            normalize_embeddings=True,
        )
        return embedding.tolist()


if __name__ == "__main__":
    # Quick manual test: python embedder.py
    embedder = HuggingFaceEmbedder()
    print(f"Loaded model: {embedder.model_name} (dim={embedder.embedding_dim})")

    sample_vec = embedder.embed_query("What is this document about?")
    print(f"Query embedding length: {len(sample_vec)}")
