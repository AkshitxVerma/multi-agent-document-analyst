from __future__ import annotations

from fastapi.testclient import TestClient

from conftest import ROOT


def _client():
    from docanalyst.api.main import app

    return TestClient(app)


def test_ask_endpoint_returns_answer_citations_and_trace(indexed):
    with _client() as c:
        r = c.post("/v1/ask", json={"question": "How much is the international meal per diem?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert "95" in body["answer"]
    assert body["citations"][0]["doc_id"] == "travel_expense_policy"
    assert set(body["trace"]["latency_ms_by_step"]) >= {"router", "retriever", "answer", "self_check"}
    assert "cost_usd" in body["trace"] and "tokens_per_sec" in body["trace"]


def test_api_key_auth(indexed, monkeypatch):
    from docanalyst.config import get_settings

    monkeypatch.setenv("AUTH_MODE", "api_key")
    monkeypatch.setenv("API_KEYS", "secret-1,secret-2")
    get_settings.cache_clear()
    with _client() as c:
        assert c.get("/healthz").status_code == 200
        assert c.post("/v1/ask", json={"question": "hi"}).status_code == 401
        assert c.post("/v1/ask", json={"question": "hi"}, headers={"X-API-Key": "nope"}).status_code == 401
        assert c.post("/v1/ask", json={"question": "hi"}, headers={"X-API-Key": "secret-2"}).status_code == 200


def test_google_id_token_mode_rejects_missing_token(indexed, monkeypatch):
    from docanalyst.config import get_settings

    monkeypatch.setenv("AUTH_MODE", "google_id_token")
    get_settings.cache_clear()
    with _client() as c:
        assert c.post("/v1/ask", json={"question": "hi"}).status_code == 401


def test_eval_harness_runs_and_aggregates(graph, indexed):
    from docanalyst.evaluation import load_dataset, markdown_report, run_eval
    from docanalyst.llm import FakeLLM

    items = load_dataset(str(ROOT / "eval" / "dataset.jsonl"))
    assert len(items) >= 40
    runs = [run_eval(graph, FakeLLM(), indexed, items, self_check=m, concurrency=2) for m in (False, True)]
    for run in runs:
        s = run["summary"]
        assert s["errors"] == 0 and s["n"] == len(items)
        assert s["route_accuracy"] == 1.0
        assert 0 <= s["faithfulness"] <= 1 and s["latency_p50_ms"] is not None
    report = markdown_report(runs, {"dataset": "x", "backend": "fake", "answer_model": "fake", "judge_model": "fake", "timestamp": "t"})
    assert "| Faithfulness |" in report and "Δ" in report


def test_paired_eval_one_run_per_question_and_resume(graph, indexed, tmp_path):
    from docanalyst.evaluation import load_dataset, run_paired
    from docanalyst.llm import FakeLLM

    items = load_dataset(str(ROOT / "eval" / "dataset.jsonl"))[:8]
    calls = {"n": 0}
    orig = graph.ask

    def counting_ask(*a, **kw):
        calls["n"] += 1
        return orig(*a, **kw)

    graph.ask = counting_ask
    progress = str(tmp_path / "progress.jsonl")
    runs = run_paired(graph, FakeLLM(), indexed, items, [False, True], progress, log=lambda m: None)
    assert calls["n"] == len(items)  # both arms from one graph run
    off, on = runs
    assert off["summary"]["n"] == on["summary"]["n"] == len(items)
    for r_off, r_on in zip(off["rows"], on["rows"]):
        assert r_off["id"] == r_on["id"]
        assert r_off["latency_ms"] <= r_on["latency_ms"] + 1e-6  # OFF is a prefix of the ON run
        assert r_off["verified"] is None
    # resume: nothing left to run
    run_paired(graph, FakeLLM(), indexed, items, [False, True], progress, log=lambda m: None)
    assert calls["n"] == len(items)
