"""
document.py
-----------
STEP 1: Document data structure.

This module defines the core data structures used throughout the
pipeline, plus the PDF loader that turns raw PDF files into `Document`
objects.

Flow:  PDF file  --(PDFLoader)-->  list[Document]  --(chunker.py)--> list[Chunk]
"""

from dataclasses import dataclass, field
from typing import Any, Optional
import os
import uuid

from pypdf import PdfReader


@dataclass
class Document:
    """
    Represents a single unit of source text before chunking.
    In this pipeline, one Document = one page of one PDF.
    """

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    doc_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", " ")
        return f"Document(id={self.doc_id[:8]}, source={self.metadata.get('source')}, page={self.metadata.get('page')}, preview='{preview}...')"


@dataclass
class Chunk:
    """
    Represents a chunk of a Document after splitting (see chunker.py).
    This is the unit that actually gets embedded and stored in ChromaDB.
    """

    content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    chunk_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    embedding: Optional[list[float]] = None

    def __repr__(self) -> str:
        preview = self.content[:80].replace("\n", " ")
        return f"Chunk(id={self.chunk_id[:8]}, source={self.metadata.get('source')}, preview='{preview}...')"


class PDFLoader:
    """
    Loads PDF files from disk and converts each page into a Document.
    """

    def __init__(self, data_dir: Optional[str] = None):
        self.data_dir = data_dir

    def load_pdf(self, pdf_path: str) -> list[Document]:
        """Load a single PDF file into a list of per-page Documents."""
        if not os.path.exists(pdf_path):
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        reader = PdfReader(pdf_path)
        source_name = os.path.basename(pdf_path)
        documents: list[Document] = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            text = text.strip()
            if not text:
                # Skip pages with no extractable text (e.g. pure images)
                continue

            documents.append(
                Document(
                    content=text,
                    metadata={
                        "source": source_name,
                        "path": pdf_path,
                        "page": page_number,
                        "total_pages": len(reader.pages),
                    },
                )
            )

        return documents

    def load_directory(self, directory: Optional[str] = None) -> list[Document]:
        """Load every .pdf file in a directory into a flat list of Documents."""
        directory = directory or self.data_dir
        if directory is None:
            raise ValueError("No directory provided and no default data_dir set.")

        all_documents: list[Document] = []
        pdf_files = sorted(f for f in os.listdir(directory) if f.lower().endswith(".pdf"))

        if not pdf_files:
            raise FileNotFoundError(f"No PDF files found in: {directory}")

        for filename in pdf_files:
            full_path = os.path.join(directory, filename)
            all_documents.extend(self.load_pdf(full_path))

        return all_documents


if __name__ == "__main__":
    # Quick manual test: python document.py
    from config import config

    loader = PDFLoader(data_dir=config.DATA_DIR)
    try:
        docs = loader.load_directory()
        print(f"Loaded {len(docs)} page-documents from {config.DATA_DIR}")
        for d in docs[:3]:
            print(d)
    except FileNotFoundError as e:
        print(e)
        print(f"Place your PDF files in: {config.DATA_DIR}")
