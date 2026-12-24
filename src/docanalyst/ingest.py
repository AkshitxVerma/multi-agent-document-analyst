"""Document ingestion: load (local dir or gs:// prefix) -> chunk -> embed -> upsert."""

from __future__ import annotations

import hashlib
import io
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from .embeddings import Embedder
from .vectorstore import Chunk, VectorStore

logger = logging.getLogger(__name__)

SUPPORTED = {".md", ".txt", ".pdf"}


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    source: str


def _pdf_text(data: bytes) -> str:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    return "\n\n".join((p.extract_text() or "") for p in reader.pages)


def _to_document(name: str, data: bytes, source: str) -> Document:
    ext = Path(name).suffix.lower()
    text = _pdf_text(data) if ext == ".pdf" else data.decode("utf-8", errors="replace")
    m = re.search(r"^#\s+(.+)$", text, re.M)
    title = m.group(1).strip() if m else Path(name).stem.replace("_", " ").title()
    return Document(doc_id=Path(name).stem, title=title, text=text, source=source)


def load_documents(path: str) -> Iterator[Document]:
    if path.startswith("gs://"):
        from google.cloud import storage

        bucket_name, _, prefix = path[5:].partition("/")
        client = storage.Client()
        for blob in client.list_blobs(bucket_name, prefix=prefix):
            if Path(blob.name).suffix.lower() in SUPPORTED:
                yield _to_document(blob.name, blob.download_as_bytes(), f"gs://{bucket_name}/{blob.name}")
        return
    root = Path(path)
    files = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in SUPPORTED)
    for p in files:
        yield _to_document(p.name, p.read_bytes(), str(p))


def chunk_document(doc: Document, chunk_size: int = 900, overlap: int = 150) -> list[Chunk]:
    """Heading-aware packing: paragraphs are packed into ~chunk_size-char chunks, each chunk is
    prefixed with the document title and current section heading so it stands alone in retrieval."""
    chunks: list[Chunk] = []
    section = ""
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        if not body:
            return
        header = f"{doc.title}" + (f" > {section}" if section else "")
        text = f"{header}\n{body}"
        cid = hashlib.sha1(f"{doc.doc_id}:{len(chunks)}:{body[:64]}".encode()).hexdigest()[:24]
        chunks.append(Chunk(chunk_id=cid, doc_id=doc.doc_id, title=doc.title, text=text, source=doc.source, position=len(chunks)))

    for para in re.split(r"\n\s*\n", doc.text):
        para = para.strip()
        if not para:
            continue
        heading = re.match(r"^(#{1,6})\s+(.+)$", para)
        if heading and "\n" not in para:
            if heading.group(1) != "#":  # top-level title is already in the header
                flush()
                buf = []
                section = heading.group(2).strip()
            continue
        if sum(len(b) for b in buf) + len(para) > chunk_size and buf:
            flush()
            tail = "\n".join(buf)[-overlap:] if overlap else ""
            buf = [tail[tail.find(" ") + 1 :]] if tail else []
        # Split very long paragraphs (e.g. PDF pages without blank lines).
        while len(para) > chunk_size:
            cut = para.rfind(". ", 0, chunk_size)
            cut = cut + 1 if cut > chunk_size // 2 else chunk_size
            buf.append(para[:cut])
            flush()
            buf = []
            para = para[cut:].strip()
        buf.append(para)
    flush()
    return chunks


def ingest(path: str, embedder: Embedder, store: VectorStore, chunk_size: int = 900, overlap: int = 150) -> dict:
    n_docs = n_chunks = 0
    for doc in load_documents(path):
        chunks = chunk_document(doc, chunk_size, overlap)
        if not chunks:
            continue
        vectors = embedder.embed([c.text for c in chunks], "RETRIEVAL_DOCUMENT")
        store.upsert(chunks, vectors)
        n_docs += 1
        n_chunks += len(chunks)
        logger.info("ingested %s (%d chunks)", doc.source, len(chunks))
    return {"documents": n_docs, "chunks": n_chunks}


def default_sample_path() -> str:
    return os.path.join(os.path.dirname(__file__), "..", "..", "data", "sample_docs")
