"""Text embedders: Vertex AI text embeddings, or a hashing embedder for offline use."""

from __future__ import annotations

import hashlib
import time
from typing import Literal, Protocol

import numpy as np

from . import textutil as tu
from .tracing import record_model_call

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]


class Embedder(Protocol):
    dim: int

    def embed(self, texts: list[str], task_type: TaskType) -> list[list[float]]: ...


class VertexEmbedder:
    def __init__(self, client, model: str, dim: int, batch_size: int = 32):
        self._client = client
        self.model = model
        self.dim = dim
        self.batch_size = batch_size

    def embed(self, texts: list[str], task_type: TaskType) -> list[list[float]]:
        from google.genai import types

        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            t0 = time.perf_counter()
            resp = self._client.models.embed_content(
                model=self.model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type, output_dimensionality=self.dim),
            )
            # The embeddings API doesn't return token counts; approximate at ~4 chars/token.
            record_model_call(self.model, "embed", sum(len(t) for t in batch) // 4, 0, time.perf_counter() - t0)
            for e in resp.embeddings:
                v = np.asarray(e.values, dtype=np.float32)
                out.append((v / (np.linalg.norm(v) or 1.0)).tolist())
        return out


class HashEmbedder:
    """Feature-hashed bag of stemmed terms + bigrams. Deterministic, no network."""

    def __init__(self, dim: int = 512):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = hashlib.blake2b(feature.encode(), digest_size=8).digest()
        idx = int.from_bytes(h[:4], "little") % self.dim
        sign = 1.0 if h[4] & 1 else -1.0
        return idx, sign

    def embed(self, texts: list[str], task_type: TaskType) -> list[list[float]]:
        out = []
        for text in texts:
            v = np.zeros(self.dim, dtype=np.float32)
            terms = [tu._stem(t) for t in tu.tokens(text)]
            for t in terms:
                i, s = self._bucket(t)
                v[i] += s
            for a, b in zip(terms, terms[1:]):
                i, s = self._bucket(f"{a}_{b}")
                v[i] += 0.5 * s
            n = np.linalg.norm(v)
            out.append((v / n if n else v).tolist())
        record_model_call("fake", "embed", sum(len(t) for t in texts) // 4, 0, 0.0)
        return out
