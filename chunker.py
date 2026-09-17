"""
chunker.py
----------
STEP 2: Recursive chunking.

Splits Documents into smaller Chunks using recursive character
splitting: it tries to split on the "biggest" separator first
(paragraphs), and only falls back to smaller separators (sentences,
words, characters) if a piece is still too big. This keeps chunks
semantically coherent instead of cutting mid-sentence whenever possible.

We use LangChain's battle-tested `RecursiveCharacterTextSplitter`
(via the lightweight standalone `langchain-text-splitters` package --
this does NOT pull in the full langchain framework).

Flow:  list[Document]  --(RecursiveChunker)-->  list[Chunk]
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter

from document import Document, Chunk
from config import config


class RecursiveChunker:
    """
    Wraps RecursiveCharacterTextSplitter and operates directly on our
    Document objects, producing Chunk objects with metadata preserved
    (and extended with chunk-level info like chunk_index).
    """

    def __init__(
        self,
        chunk_size: int = config.CHUNK_SIZE,
        chunk_overlap: int = config.CHUNK_OVERLAP,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        # Default separator hierarchy: paragraph -> line -> sentence -> word -> char
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )

    def chunk_document(self, document: Document) -> list[Chunk]:
        """Split a single Document into one or more Chunks."""
        text_pieces = self.splitter.split_text(document.content)

        chunks: list[Chunk] = []
        for i, piece in enumerate(text_pieces):
            chunk_metadata = dict(document.metadata)  # copy, don't mutate original
            chunk_metadata.update(
                {
                    "parent_doc_id": document.doc_id,
                    "chunk_index": i,
                    "num_chunks_in_doc": len(text_pieces),
                }
            )
            chunks.append(Chunk(content=piece, metadata=chunk_metadata))

        return chunks

    def chunk_documents(self, documents: list[Document]) -> list[Chunk]:
        """Split a list of Documents into a flat list of Chunks."""
        all_chunks: list[Chunk] = []
        for doc in documents:
            all_chunks.extend(self.chunk_document(doc))
        return all_chunks


if __name__ == "__main__":
    # Quick manual test: python chunker.py
    from document import PDFLoader

    loader = PDFLoader(data_dir=config.DATA_DIR)
    docs = loader.load_directory()

    chunker = RecursiveChunker()
    chunks = chunker.chunk_documents(docs)

    print(f"{len(docs)} documents -> {len(chunks)} chunks")
    for c in chunks[:3]:
        print(c)
