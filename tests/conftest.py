from __future__ import annotations

import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def settings(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKEND", "fake")
    monkeypatch.setenv("LOCAL_INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("AUTH_MODE", "none")
    monkeypatch.setenv("STRUCTURED_LOGS", "false")
    from docanalyst.config import Settings, get_settings

    get_settings.cache_clear()
    yield Settings()
    get_settings.cache_clear()


@pytest.fixture()
def indexed(settings):
    from docanalyst.factory import build_embedder, build_store
    from docanalyst.ingest import ingest

    stats = ingest(str(ROOT / "data" / "sample_docs"), build_embedder(settings), build_store(settings))
    assert stats["documents"] == 6
    return settings


@pytest.fixture()
def graph(indexed):
    from docanalyst.factory import build_graph

    return build_graph(indexed)
