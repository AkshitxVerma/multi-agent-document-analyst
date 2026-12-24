"""Runtime configuration, read from environment variables.

Everything has a local-friendly default so `BACKEND=fake` runs with no cloud access.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache


def _env(name: str, default: str = "") -> str:
    return os.environ.get(name, default).strip()


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    return int(raw) if raw else default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    return float(raw) if raw else default


@dataclass(frozen=True)
class Settings:
    # --- backends -----------------------------------------------------------
    # "vertex": Gemini + Vertex embeddings + Vertex AI Vector Search + Firestore
    # "fake":   deterministic offline stand-ins (tests, local demo, CI)
    backend: str = field(default_factory=lambda: _env("BACKEND", "fake"))
    # "vertex" (managed Vector Search index) or "local" (numpy file); defaults per backend
    vector_store: str = field(default_factory=lambda: _env("VECTOR_STORE", ""))

    # --- GCP ----------------------------------------------------------------
    project: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_PROJECT"))
    location: str = field(default_factory=lambda: _env("GOOGLE_CLOUD_LOCATION", "us-central1"))

    # --- models -------------------------------------------------------------
    # Model IDs are configurable; check Vertex AI model garden for current versions.
    router_model: str = field(default_factory=lambda: _env("ROUTER_MODEL", "gemini-2.5-flash"))
    answer_model: str = field(default_factory=lambda: _env("ANSWER_MODEL", "gemini-2.5-flash"))
    critic_model: str = field(default_factory=lambda: _env("CRITIC_MODEL", "gemini-2.5-flash"))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", "gemini-2.5-pro"))
    embedding_model: str = field(default_factory=lambda: _env("EMBEDDING_MODEL", "text-embedding-005"))
    embedding_dim: int = field(default_factory=lambda: _env_int("EMBEDDING_DIM", 768))

    # --- Vertex AI Vector Search -------------------------------------------
    index_id: str = field(default_factory=lambda: _env("VECTOR_INDEX_ID"))
    index_endpoint_id: str = field(default_factory=lambda: _env("VECTOR_INDEX_ENDPOINT_ID"))
    deployed_index_id: str = field(default_factory=lambda: _env("VECTOR_DEPLOYED_INDEX_ID", "docanalyst_deployed"))
    firestore_collection: str = field(default_factory=lambda: _env("FIRESTORE_COLLECTION", "docanalyst_chunks"))
    firestore_database: str = field(default_factory=lambda: _env("FIRESTORE_DATABASE", "(default)"))

    # --- local vector store -------------------------------------------------
    local_index_path: str = field(default_factory=lambda: _env("LOCAL_INDEX_PATH", ".index/local_index.json"))

    # --- retrieval / graph --------------------------------------------------
    top_k: int = field(default_factory=lambda: _env_int("TOP_K", 5))
    min_score: float = field(default_factory=lambda: _env_float("MIN_RETRIEVAL_SCORE", 0.0))
    chunk_size: int = field(default_factory=lambda: _env_int("CHUNK_SIZE", 900))
    chunk_overlap: int = field(default_factory=lambda: _env_int("CHUNK_OVERLAP", 150))
    self_check_enabled: bool = field(default_factory=lambda: _env_bool("SELF_CHECK_ENABLED", True))
    max_revisions: int = field(default_factory=lambda: _env_int("MAX_REVISIONS", 2))
    max_retrieval_expansions: int = field(default_factory=lambda: _env_int("MAX_RETRIEVAL_EXPANSIONS", 1))

    # --- API / auth ---------------------------------------------------------
    # "none" | "api_key" | "google_id_token"
    auth_mode: str = field(default_factory=lambda: _env("AUTH_MODE", "none"))
    api_keys: tuple[str, ...] = field(
        default_factory=lambda: tuple(k.strip() for k in _env("API_KEYS").split(",") if k.strip())
    )
    auth_audience: str = field(default_factory=lambda: _env("AUTH_AUDIENCE"))
    allowed_emails: tuple[str, ...] = field(
        default_factory=lambda: tuple(e.strip().lower() for e in _env("ALLOWED_EMAILS").split(",") if e.strip())
    )
    allowed_domain: str = field(default_factory=lambda: _env("ALLOWED_DOMAIN").lower())

    # --- observability ------------------------------------------------------
    enable_cloud_trace: bool = field(default_factory=lambda: _env_bool("ENABLE_CLOUD_TRACE", False))

    @property
    def resolved_vector_store(self) -> str:
        if self.vector_store:
            return self.vector_store
        return "vertex" if self.backend == "vertex" else "local"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
