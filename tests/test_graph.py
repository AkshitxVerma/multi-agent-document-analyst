from __future__ import annotations

from docanalyst.config import Settings
from docanalyst.embeddings import HashEmbedder
from docanalyst.graph import DocAnalystGraph
from docanalyst.ingest import Document, chunk_document
from docanalyst.llm import FakeLLM
from docanalyst.schemas import Critique, DraftAnswer
from docanalyst.tracing import Trace, cost_usd


def test_chunking_keeps_section_headers():
    doc = Document("d", "Policy", "# Policy\n\n## Section A\n\n" + ("word " * 400) + "\n\n## Section B\n\nshort text here", "x")
    chunks = chunk_document(doc, chunk_size=500, overlap=50)
    assert len(chunks) >= 3
    assert chunks[0].text.startswith("Policy > Section A")
    assert chunks[-1].text.startswith("Policy > Section B")
    assert len({c.chunk_id for c in chunks}) == len(chunks)


def test_retrieve_answer_and_verify(graph):
    trace = Trace()
    res = graph.ask("What is the minimum password length?", trace=trace)
    assert res["route"] == "retrieve"
    assert "14 characters" in res["answer"]
    assert res["verified"] is True
    assert res["citations"] and res["citations"][0]["doc_id"] == "information_security_policy"
    steps = [s.name for s in trace.spans]
    assert steps == ["router", "retriever", "answer", "self_check", "finalize"]
    summary = trace.summary()
    assert summary["input_tokens"] > 0 and summary["total_latency_ms"] > 0


def test_self_check_can_be_disabled(graph):
    trace = Trace()
    res = graph.ask("How many volunteering days do employees get?", self_check=False, trace=trace)
    assert res["verified"] is None
    assert "self_check" not in [s.name for s in trace.spans]


def test_direct_and_out_of_scope_routes(graph):
    assert graph.ask("Hello!")["route"] == "direct"
    res = graph.ask("Write me a poem about the ocean.")
    assert res["route"] == "out_of_scope" and res["citations"] == []


class _HallucinatingLLM(FakeLLM):
    """Answer agent invents a claim on its first draft; critic catches it; revision fixes it."""

    def __init__(self):
        self.answer_calls = 0
        self.critic_calls = 0

    def _answer(self, question, documents, critique=None, draft=None):
        self.answer_calls += 1
        good = super()._answer(question, documents)
        if critique is None:
            return DraftAnswer(answer=good.answer + " Executives get unlimited hotel budgets.", citations=good.citations, insufficient_context=False)
        return good

    def _critic(self, question, documents, draft):
        self.critic_calls += 1
        return super()._critic(question, documents, draft)


def test_self_check_triggers_revision(indexed):
    from docanalyst.factory import build_embedder, build_store

    llm = _HallucinatingLLM()
    g = DocAnalystGraph(indexed, llm, build_embedder(indexed), build_store(indexed))
    trace = Trace()
    res = g.ask("What is the nightly hotel cap in London?", trace=trace)
    assert res["revisions"] == 1
    assert res["verified"] is True
    assert "unlimited" not in res["answer"]
    assert [s.name for s in trace.spans].count("revise") == 1


class _AlwaysRejectCritic(FakeLLM):
    def _critic(self, question, documents, draft):
        return Critique(sources_contain_answer=True, faithful=False, answers_question=True, citations_valid=True,
                        unsupported_claims=["x"], needs_more_context=False, feedback="fix")


def test_revision_loop_is_bounded_and_abstains(indexed):
    from docanalyst.factory import build_embedder, build_store

    g = DocAnalystGraph(indexed, _AlwaysRejectCritic(), build_embedder(indexed), build_store(indexed))
    res = g.ask("What is the mileage rate?")
    assert res["revisions"] == indexed.max_revisions
    assert res["verified"] is False
    assert res["answer"].startswith("I couldn't find")


class _NeedsMoreContextCritic(FakeLLM):
    def __init__(self):
        self.calls = 0

    def _critic(self, question, documents, draft):
        self.calls += 1
        if self.calls == 1:
            return Critique(sources_contain_answer=True, faithful=True, answers_question=False, citations_valid=True,
                            unsupported_claims=[], needs_more_context=True, feedback="missing detail")
        return super()._critic(question, documents, draft)


def test_critic_can_trigger_broader_retrieval(indexed):
    from docanalyst.factory import build_store

    g = DocAnalystGraph(indexed, _NeedsMoreContextCritic(), HashEmbedder(), build_store(indexed))
    trace = Trace()
    res = g.ask("How long can I work from another country each year?", trace=trace)
    assert res["retrieval_expansions"] == 1
    assert [s.name for s in trace.spans].count("retriever") == 2
    retr = [s for s in trace.spans if s.name == "retriever"]
    assert retr[1].attrs["k"] == 2 * retr[0].attrs["k"]


def test_cost_table_prefix_match():
    assert cost_usd("gemini-2.5-flash", 1_000_000, 0) == 0.30
    assert cost_usd("gemini-2.5-flash-lite", 0, 1_000_000) == 0.40
    assert cost_usd("unknown-model", 1000, 1000) == 0.0


def test_settings_defaults():
    s = Settings()
    assert s.resolved_vector_store in {"local", "vertex"}


class _SourcesLackAnswerCritic(FakeLLM):
    """Drafter answers from related-but-wrong text; critic says the sources don't contain the answer."""

    def __init__(self, needs_more_context=False):
        self.needs_more_context = needs_more_context
        self.calls = 0

    def _answer(self, question, documents, critique=None, draft=None):
        return DraftAnswer(answer="Reimbursements are paid in the next payroll cycle. [1]", citations=[1], insufficient_context=False)

    def _critic(self, question, documents, draft):
        self.calls += 1
        return Critique(sources_contain_answer=False, faithful=True, answers_question=False, citations_valid=True,
                        unsupported_claims=[], needs_more_context=self.needs_more_context, feedback="off-topic")


def test_abstains_when_sources_do_not_contain_answer(indexed):
    from docanalyst.factory import build_embedder, build_store

    g = DocAnalystGraph(indexed, _SourcesLackAnswerCritic(), build_embedder(indexed), build_store(indexed))
    trace = Trace()
    res = g.ask("How much is the gym membership reimbursement?", trace=trace)
    assert res["answer"].startswith("I couldn't find")
    assert res["citations"] == []
    assert res["revisions"] == 0  # rewording can't fix missing evidence
    assert "revise" not in [s.name for s in trace.spans]


def test_searches_wider_once_before_abstaining(indexed):
    from docanalyst.factory import build_embedder, build_store

    critic = _SourcesLackAnswerCritic(needs_more_context=True)
    g = DocAnalystGraph(indexed, critic, build_embedder(indexed), build_store(indexed))
    res = g.ask("How much is the gym membership reimbursement?")
    assert res["retrieval_expansions"] == 1 and critic.calls == 2
    assert res["answer"].startswith("I couldn't find")


class _FalseRefusalCritic(FakeLLM):
    """Drafter wrongly declines first; critic says the sources DO contain it, so the graph must revise."""

    def __init__(self):
        self.answers = 0

    def _answer(self, question, documents, critique=None, draft=None):
        self.answers += 1
        if critique is None:
            return DraftAnswer(answer="The provided documents do not contain this information.", citations=[], insufficient_context=True)
        return super()._answer(question, documents)

    def _critic(self, question, documents, draft):
        if "do not contain" in draft:
            return Critique(sources_contain_answer=True, faithful=True, answers_question=False, citations_valid=True,
                            unsupported_claims=[], needs_more_context=False, feedback="source [1] answers this")
        return super()._critic(question, documents, draft)


def test_false_refusal_is_revised(indexed):
    from docanalyst.factory import build_embedder, build_store

    g = DocAnalystGraph(indexed, _FalseRefusalCritic(), build_embedder(indexed), build_store(indexed))
    res = g.ask("What is the minimum password length?")
    assert res["revisions"] == 1 and res["verified"] is True
    assert "14 characters" in res["answer"]
