"""Wire concrete backends from Settings."""

from __future__ import annotations

from .config import Settings
from .genai_client import make_genai_client
from .embeddings import Embedder, HashEmbedder, VertexEmbedder
from .graph import DocAnalystGraph
from .llm import LLM, FakeLLM, GeminiLLM
from .vectorstore import LocalVectorStore, VectorStore, VertexVectorStore


REAL_BACKENDS = {"vertex", "gemini_api"}


def build_llm(s: Settings) -> LLM:
    if s.backend in REAL_BACKENDS:
        return GeminiLLM(make_genai_client(s))
    if s.backend == "fake":
        return FakeLLM()
    raise ValueError(f"unknown BACKEND {s.backend!r}")


def build_embedder(s: Settings) -> Embedder:
    if s.backend in REAL_BACKENDS:
        return VertexEmbedder(make_genai_client(s), s.embedding_model, s.embedding_dim)
    return HashEmbedder()


def build_store(s: Settings) -> VectorStore:
    if s.resolved_vector_store == "vertex":
        return VertexVectorStore(
            s.project, s.location, s.index_id, s.index_endpoint_id, s.deployed_index_id,
            s.firestore_collection, s.firestore_database,
        )
    return LocalVectorStore(s.local_index_path)


def build_graph(s: Settings) -> DocAnalystGraph:
    return DocAnalystGraph(s, build_llm(s), build_embedder(s), build_store(s))
