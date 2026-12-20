"""
vector_store.py
----------------
STEP 4: Vector storage with ChromaDB.

Stores embedded Chunks in a persistent ChromaDB collection on disk,
and lets us query it for the most similar chunks to a given query
vector.

We pass embeddings in ourselves (computed by embedder.py) rather than
relying on Chroma's built-in embedding function, so the embedding
model used for storage and querying is always the same one and is
fully under our control.

Flow:  list[Chunk] (with .embedding set)  --(ChromaVectorStore.add_chunks)-->  persisted in ChromaDB
       query_embedding  --(ChromaVectorStore.query)-->  top-k matching chunks
"""

import os

# Must be set before chromadb is imported to fully disable its telemetry
# (avoids a harmless but noisy "Failed to send telemetry event" warning
# caused by a posthog version mismatch in some chromadb releases).
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import chromadb
from chromadb.config import Settings

from document import Chunk
from config import config


class ChromaVectorStore:
    def __init__(
        self,
        persist_dir: str = config.CHROMA_PERSIST_DIR,
        collection_name: str = config.COLLECTION_NAME,
    ):
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False),
        )
        # cosine distance space matches the normalized embeddings we store
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add_chunks(self, chunks: list[Chunk]) -> None:
        """Add a list of embedded Chunks to the collection."""
        if not chunks:
            return

        missing = [c.chunk_id for c in chunks if c.embedding is None]
        if missing:
            raise ValueError(
                f"{len(missing)} chunk(s) have no embedding set. "
                "Run them through HuggingFaceEmbedder.embed_chunks() first."
            )

        self.collection.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=[c.embedding for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[self._clean_metadata(c.metadata) for c in chunks],
        )

    def query(
        self,
        query_embedding: list[float],
        top_k: int = config.TOP_K,
        where: dict | None = None,
    ) -> list[dict]:
        """
        Query the collection for the top_k most similar chunks to
        query_embedding. Returns a list of dicts with content, metadata,
        and distance, ordered from most to least similar.

        `where` is an optional ChromaDB metadata filter (e.g.
        {"candidate_name": "Anirudh Kulkarni"} or
        {"candidate_name": {"$in": [...]}}) -- when given, only chunks
        matching it are even considered, so a wrong-person chunk can never
        be retrieved regardless of how similar its embedding looks.
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where,
        )

        hits = []
        ids = results["ids"][0]
        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for chunk_id, content, metadata, distance in zip(ids, documents, metadatas, distances):
            hits.append(
                {
                    "chunk_id": chunk_id,
                    "content": content,
                    "metadata": metadata,
                    "distance": distance,
                }
            )
        return hits

    def count(self) -> int:
        return self.collection.count()

    def iter_chunks(self, batch: int = 2000):
        """Yields (chunk_id, text, metadata) for every stored chunk, in pages (no embeddings)."""
        offset = 0
        while True:
            got = self.collection.get(include=["metadatas", "documents"], limit=batch, offset=offset)
            ids = got.get("ids") or []
            if not ids:
                break
            for chunk_id, meta, text in zip(ids, got["metadatas"], got["documents"]):
                yield chunk_id, text or "", meta or {}
            offset += len(ids)

    def documents_overview(self) -> dict[str, dict]:
        """
        {source: {"owner", "pages", "sample"}} for every PDF already stored, where
        "sample" is the text of its first two pages. Used once to build the router's
        catalog for collections ingested before catalog.py existed (one pass, no
        embeddings involved).
        """
        pages: dict[str, dict[int, list[str]]] = {}
        owners: dict[str, str] = {}
        for _id, text, meta in self.iter_chunks():
            source = meta.get("source", "unknown")
            page = int(meta.get("page", 0) or 0)
            pages.setdefault(source, {}).setdefault(page, []).append(text)
            owners.setdefault(source, meta.get("candidate_name", ""))
        overview = {}
        for source, by_page in pages.items():
            first = sorted(by_page)[:2]
            overview[source] = {"owner": owners.get(source, ""), "pages": len(by_page),
                                "sample": "\n".join(" ".join(by_page[p]) for p in first)}
        return overview

    def reset(self) -> None:
        """Delete and recreate the collection (useful when re-ingesting from scratch)."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    @staticmethod
    def _clean_metadata(metadata: dict) -> dict:
        """Chroma metadata values must be str, int, float, or bool -- drop anything else."""
        return {
            k: v
            for k, v in metadata.items()
            if isinstance(v, (str, int, float, bool))
        }


if __name__ == "__main__":
    # Quick manual test: python vector_store.py
    store = ChromaVectorStore()
    print(f"Collection '{store.collection_name}' has {store.count()} chunks stored.")
