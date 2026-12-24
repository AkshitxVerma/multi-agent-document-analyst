"""Vector stores.

`VertexVectorStore` uses a managed Vertex AI Vector Search index (stream updates,
public endpoint) for ANN search and Firestore for chunk text + metadata, keyed by
datapoint id. `LocalVectorStore` is an exact numpy search persisted to a JSON file.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    source: str = ""
    position: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class SearchHit:
    chunk: Chunk
    score: float

    def to_doc(self) -> dict:
        return {**asdict(self.chunk), "score": round(float(self.score), 4)}


class VectorStore(Protocol):
    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None: ...

    def search(self, vector: list[float], k: int) -> list[SearchHit]: ...

    def count(self) -> int | None: ...


class LocalVectorStore:
    def __init__(self, path: str):
        self.path = path
        self._chunks: dict[str, Chunk] = {}
        self._vectors: dict[str, np.ndarray] = {}
        self._matrix: np.ndarray | None = None
        self._ids: list[str] = []
        if os.path.exists(path):
            with open(path) as f:
                data = json.load(f)
            for row in data["rows"]:
                c = Chunk(**row["chunk"])
                self._chunks[c.chunk_id] = c
                self._vectors[c.chunk_id] = np.asarray(row["vector"], dtype=np.float32)
            self._rebuild()

    def _rebuild(self) -> None:
        self._ids = list(self._chunks)
        self._matrix = np.vstack([self._vectors[i] for i in self._ids]) if self._ids else None

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        for c, v in zip(chunks, vectors, strict=True):
            self._chunks[c.chunk_id] = c
            self._vectors[c.chunk_id] = np.asarray(v, dtype=np.float32)
        self._rebuild()
        self._save()

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        rows = [{"chunk": asdict(self._chunks[i]), "vector": self._vectors[i].tolist()} for i in self._ids]
        tmp = self.path + ".tmp"
        with open(tmp, "w") as f:
            json.dump({"rows": rows}, f)
        os.replace(tmp, self.path)

    def search(self, vector: list[float], k: int) -> list[SearchHit]:
        if self._matrix is None:
            return []
        scores = self._matrix @ np.asarray(vector, dtype=np.float32)
        top = np.argsort(-scores)[:k]
        return [SearchHit(self._chunks[self._ids[i]], float(scores[i])) for i in top]

    def count(self) -> int:
        return len(self._ids)


class VertexVectorStore:
    """Vertex AI Vector Search (ANN) + Firestore (chunk payloads)."""

    UPSERT_BATCH = 100

    def __init__(
        self,
        project: str,
        location: str,
        index_id: str,
        index_endpoint_id: str,
        deployed_index_id: str,
        firestore_collection: str,
        firestore_database: str = "(default)",
    ):
        from google.cloud import aiplatform, firestore

        if not (index_id and index_endpoint_id):
            raise ValueError("VECTOR_INDEX_ID and VECTOR_INDEX_ENDPOINT_ID must be set for the vertex vector store")
        aiplatform.init(project=project, location=location)
        self._index = aiplatform.MatchingEngineIndex(index_name=index_id)
        self._endpoint = aiplatform.MatchingEngineIndexEndpoint(index_endpoint_name=index_endpoint_id)
        self._deployed_index_id = deployed_index_id
        self._db = firestore.Client(project=project, database=firestore_database)
        self._col = self._db.collection(firestore_collection)

    def upsert(self, chunks: list[Chunk], vectors: list[list[float]]) -> None:
        from google.cloud.aiplatform_v1.types import IndexDatapoint

        for i in range(0, len(chunks), self.UPSERT_BATCH):
            cs, vs = chunks[i : i + self.UPSERT_BATCH], vectors[i : i + self.UPSERT_BATCH]
            # Write payloads first so a searchable datapoint always has text behind it.
            batch = self._db.batch()
            for c in cs:
                batch.set(self._col.document(c.chunk_id), asdict(c))
            batch.commit()
            self._index.upsert_datapoints(
                datapoints=[
                    IndexDatapoint(
                        datapoint_id=c.chunk_id,
                        feature_vector=v,
                        restricts=[IndexDatapoint.Restriction(namespace="doc_id", allow_list=[c.doc_id])],
                    )
                    for c, v in zip(cs, vs, strict=True)
                ]
            )

    def search(self, vector: list[float], k: int) -> list[SearchHit]:
        neighbors = self._endpoint.find_neighbors(
            deployed_index_id=self._deployed_index_id, queries=[vector], num_neighbors=k
        )
        matches = neighbors[0] if neighbors else []
        if not matches:
            return []
        snaps = self._db.get_all([self._col.document(m.id) for m in matches])
        by_id = {s.id: Chunk(**s.to_dict()) for s in snaps if s.exists}
        # Index uses DOT_PRODUCT_DISTANCE on unit vectors: the returned "distance" is the
        # dot product (cosine similarity), so higher is better.
        return [SearchHit(by_id[m.id], float(m.distance)) for m in matches if m.id in by_id]

    def count(self) -> int | None:
        return None
