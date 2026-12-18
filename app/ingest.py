from pathlib import Path
import re
import uuid

import chromadb
from fastembed import TextEmbedding
import pymupdf

from app.config import CHROMA_PATH


def _split_into_units(text: str, max_len: int) -> list[str]:
    """Split text on paragraph, sentence, and (if needed) word boundaries."""
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []

    units: list[str] = []
    paragraphs = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n{2,}", normalized)]

    for para in paragraphs:
        if not para:
            continue
        if len(para) <= max_len:
            units.append(para)
            continue

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        for sentence in sentences:
            if len(sentence) <= max_len:
                units.append(sentence)
                continue

            # Fallback for very long sentences without punctuation
            words = sentence.split(" ")
            buf = ""
            for word in words:
                if len(word) > max_len:
                    if buf:
                        units.append(buf)
                        buf = ""
                    for i in range(0, len(word), max_len):
                        units.append(word[i : i + max_len])
                    continue
                candidate = f"{buf} {word}".strip() if buf else word
                if len(candidate) <= max_len:
                    buf = candidate
                else:
                    if buf:
                        units.append(buf)
                    buf = word
            if buf:
                units.append(buf)

    return units


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 60) -> list[str]:
    """Group text units into ~chunk_size chunks with ~overlap trailing context."""
    units = _split_into_units(text, chunk_size)
    if not units:
        return []

    chunks: list[str] = []
    current = ""

    for unit in units:
        candidate = f"{current} {unit}".strip() if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue

        if current:
            chunks.append(current)
            tail = ""
            if overlap > 0 and len(current) > overlap:
                raw_tail = current[-overlap:]
                if current[-overlap - 1].isspace():
                    tail = raw_tail.lstrip()
                else:
                    first_space = raw_tail.find(" ")
                    tail = raw_tail[first_space + 1 :].lstrip() if first_space != -1 else ""
            elif overlap > 0:
                tail = current

            with_tail = f"{tail} {unit}".strip() if tail else unit
            current = with_tail if len(with_tail) <= chunk_size else unit
        else:
            current = unit

    if current:
        chunks.append(current)

    return chunks


class DocumentIngestor:
    """Extracts, chunks, embeds, and stores PDF documents in ChromaDB."""

    def __init__(
        self,
        chroma_path: str = CHROMA_PATH,
        collection_name: str = "knowledge_base",
        model_name: str = "BAAI/bge-small-en-v1.5",
    ) -> None:
        self.client = chromadb.PersistentClient(path=chroma_path)
        self.collection = self.client.get_or_create_collection(name=collection_name)
        self.embedder = TextEmbedding(model_name=model_name)

    def ingest_pdf(
        self,
        pdf_source: bytes | str | Path,
        filename: str | None = None,
        chunk_size: int = 500,
        overlap: int = 60,
        replace: bool = True,
    ) -> int:
        """Extract text page-by-page from a PDF, chunk, embed, and store in ChromaDB.

        Returns the number of chunks stored.
        """
        if isinstance(pdf_source, (str, Path)):
            path = Path(pdf_source)
            doc_name = filename or path.name
            doc = pymupdf.open(path)
        else:
            doc_name = filename or "uploaded.pdf"
            doc = pymupdf.open(stream=pdf_source, filetype="pdf")

        documents: list[str] = []
        metadatas: list[dict[str, str | int]] = []
        ids: list[str] = []

        try:
            for page_index in range(len(doc)):
                page_number = page_index + 1
                page_text = doc[page_index].get_text("text")
                chunks = _chunk_text(page_text, chunk_size=chunk_size, overlap=overlap)
                for chunk_idx, chunk in enumerate(chunks):
                    documents.append(chunk)
                    metadatas.append({"source": doc_name, "page": page_number})
                    ids.append(f"{doc_name}::p{page_number}::c{chunk_idx}::{uuid.uuid4().hex[:8]}")
        finally:
            doc.close()

        if not documents:
            return 0

        if replace:
            self.delete_document(doc_name)

        embeddings = [emb.tolist() for emb in self.embedder.embed(documents)]
        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        return len(documents)

    def list_document_details(self) -> list[dict[str, str | int]]:
        """Return sorted document entries with filename and chunk count."""
        results = self.collection.get(include=["metadatas"])
        metadatas = results.get("metadatas") or []
        counts: dict[str, int] = {}
        for meta in metadatas:
            if isinstance(meta, dict) and isinstance(meta.get("source"), str):
                name = meta["source"]
                counts[name] = counts.get(name, 0) + 1
        return [{"filename": name, "chunks": counts[name]} for name in sorted(counts)]

    def list_documents(self) -> list[str]:
        """Return a sorted list of unique uploaded filenames in the collection."""
        return [str(item["filename"]) for item in self.list_document_details()]

    def delete_document(self, filename: str) -> int:
        """Delete all chunks matching the given source filename.

        Returns the number of deleted chunks.
        """
        existing = self.collection.get(where={"source": filename}, include=[])
        ids = existing.get("ids") or []
        if not ids:
            return 0
        self.collection.delete(where={"source": filename})
        return len(ids)
