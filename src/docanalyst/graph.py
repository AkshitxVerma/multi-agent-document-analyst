"""The agent graph: router -> retriever -> answer -> self-check (-> revise / re-retrieve) -> finalize.

                    ┌──────────► direct ───────────────────────────┐
    START ─► router ┼──────────► refuse ───────────────────────────┤
                    └─► retriever ─► answer ─► self_check ─► finalize ─► END
                           ▲           ▲            │
                           │           └─ revise ───┤  (critique failed, revisions left)
                           └──── expand_search ─────┘  (critic says context is incomplete)

Each node opens a tracing span, so every request yields latency/tokens/cost per step.
"""

from __future__ import annotations

import re
from typing import Any, Literal, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from . import prompts as P
from .config import Settings
from .embeddings import Embedder
from .llm import LLM
from .schemas import Critique, DraftAnswer, RouteDecision
from .tracing import Trace, set_span_attr
from .vectorstore import VectorStore


class GraphState(TypedDict, total=False):
    question: str
    top_k: int
    self_check: bool
    # router
    route: str
    route_reason: str
    search_query: str
    # retriever
    documents: list[dict]
    expansions: int
    # answer
    draft: str
    citations: list[int]
    insufficient_context: bool
    revisions: int
    # self-check
    critique: dict | None
    critique_history: list[dict]
    next_action: str
    # output
    answer: str
    verified: bool | None
    # snapshot of the first draft, i.e. the answer the pipeline gives with self-check off
    first_draft: dict | None


def _trace(config: RunnableConfig) -> Trace:
    trace = (config or {}).get("configurable", {}).get("trace")
    return trace if trace is not None else Trace()


class DocAnalystGraph:
    def __init__(self, settings: Settings, llm: LLM, embedder: Embedder, store: VectorStore):
        self.s = settings
        self.llm = llm
        self.embedder = embedder
        self.store = store
        self.app = self._build()

    # ------------------------------------------------------------------ nodes

    def router(self, state: GraphState, config: RunnableConfig) -> GraphState:
        with _trace(config).span("router"):
            q = state["question"]
            decision: RouteDecision = self.llm.structured(
                task="router",
                model=self.s.router_model,
                system=P.ROUTER_SYSTEM,
                prompt=P.ROUTER_PROMPT.format(question=q),
                schema=RouteDecision,
                inputs={"question": q},
            )
            set_span_attr("route", decision.route)
            return {
                "route": decision.route,
                "route_reason": decision.reason,
                "search_query": decision.search_query.strip() or q,
            }

    def retriever(self, state: GraphState, config: RunnableConfig) -> GraphState:
        expansions = state.get("expansions", 0)
        with _trace(config).span("retriever", expansion=expansions):
            k = state.get("top_k") or self.s.top_k
            k = k * (2**expansions)
            queries = [state.get("search_query") or state["question"]]
            if expansions or queries[0] != state["question"]:
                queries.append(state["question"])  # also search the raw question for recall
            vectors = self.embedder.embed(queries, "RETRIEVAL_QUERY")
            best: dict[str, dict] = {}
            for vec in vectors:
                for hit in self.store.search(vec, k):
                    if hit.score < self.s.min_score:
                        continue
                    doc = hit.to_doc()
                    prev = best.get(doc["chunk_id"])
                    if prev is None or doc["score"] > prev["score"]:
                        best[doc["chunk_id"]] = doc
            docs = sorted(best.values(), key=lambda d: -d["score"])[:k]
            set_span_attr("k", k)
            set_span_attr("hits", len(docs))
            update: GraphState = {"documents": docs}
            if expansions:  # fresh context -> fresh draft
                update.update({"draft": "", "critique": None})
            return update

    def answer(self, state: GraphState, config: RunnableConfig) -> GraphState:
        revising = bool(state.get("critique") and state.get("draft"))
        with _trace(config).span("revise" if revising else "answer"):
            docs = state.get("documents", [])
            revision_block = ""
            inputs: dict[str, Any] = {"question": state["question"], "documents": docs}
            if revising:
                c = state["critique"]
                revision_block = P.REVISION_BLOCK.format(
                    draft=state["draft"],
                    feedback=c.get("feedback") or "(none)",
                    unsupported="\n".join(f"- {x}" for x in c.get("unsupported_claims", [])) or "(none)",
                )
                inputs.update({"critique": c, "draft": state["draft"]})
            draft: DraftAnswer = self.llm.structured(
                task="answer",
                model=self.s.answer_model,
                system=P.ANSWER_SYSTEM,
                prompt=P.ANSWER_PROMPT.format(
                    question=state["question"], sources=P.format_sources(docs), revision_block=revision_block
                ),
                schema=DraftAnswer,
                inputs=inputs,
            )
            valid = [i for i in draft.citations if 1 <= i <= len(docs)]
            update: GraphState = {}
            if not state.get("first_draft"):
                update["first_draft"] = {
                    "answer": draft.answer.strip(), "citations": valid,
                    "insufficient_context": draft.insufficient_context, "documents": docs,
                }
            return update | {
                "draft": draft.answer.strip(),
                "citations": valid,
                "insufficient_context": draft.insufficient_context,
                "revisions": state.get("revisions", 0) + (1 if revising else 0),
            }

    def self_check(self, state: GraphState, config: RunnableConfig) -> GraphState:
        with _trace(config).span("self_check", revision=state.get("revisions", 0)):
            docs = state.get("documents", [])
            critique: Critique = self.llm.structured(
                task="critic",
                model=self.s.critic_model,
                system=P.CRITIC_SYSTEM,
                prompt=P.CRITIC_PROMPT.format(
                    question=state["question"], sources=P.format_sources(docs), draft=state["draft"]
                ),
                schema=Critique,
                inputs={"question": state["question"], "documents": docs, "draft": state["draft"]},
            )
            passed = critique.passed(draft_declined=bool(state.get("insufficient_context")))
            c = critique.model_dump() | {"passed": passed}
            can_expand = state.get("expansions", 0) < self.s.max_retrieval_expansions
            if passed:
                action = "finalize"
            elif not critique.sources_contain_answer:
                # Rewording can't fix missing evidence: search wider once if the critic thinks it may help,
                # otherwise abstain.
                action = "expand_search" if critique.needs_more_context and can_expand else "abstain"
            elif critique.needs_more_context and can_expand:
                action = "expand_search"
            elif state.get("revisions", 0) < self.s.max_revisions:
                action = "revise"
            else:
                action = "finalize"
            set_span_attr("passed", passed)
            set_span_attr("next", action)
            update: GraphState = {
                "critique": c,
                "critique_history": [*state.get("critique_history", []), c],
                "next_action": action,
            }
            if action == "expand_search":
                update["expansions"] = state.get("expansions", 0) + 1
            return update

    def finalize(self, state: GraphState, config: RunnableConfig) -> GraphState:
        with _trace(config).span("finalize"):
            critique = state.get("critique")
            draft = state.get("draft", "")
            if critique is None:  # self-check disabled
                return {"answer": draft, "verified": None}
            if critique["passed"]:
                return {"answer": draft, "verified": True}
            if not critique["sources_contain_answer"]:
                # The documents don't hold the answer: decline instead of shipping related-but-wrong text.
                return {"answer": P.INSUFFICIENT_REPLY, "citations": [], "verified": True, "insufficient_context": True}
            if not (critique["faithful"] and critique["answers_question"]):
                # Out of revisions and still unsupported or off-topic: abstain rather than ship it.
                return {
                    "answer": P.INSUFFICIENT_REPLY
                    + " I found related material but could not produce an answer fully supported by it; "
                    "see the cited sources.",
                    "verified": False,
                }
            return {"answer": draft, "verified": False}  # only citation formatting failed

    def direct(self, state: GraphState, config: RunnableConfig) -> GraphState:
        with _trace(config).span("direct"):
            reply = self.llm.text(
                task="direct",
                model=self.s.router_model,
                system=P.DIRECT_SYSTEM,
                prompt=state["question"],
                inputs={"question": state["question"]},
            )
            return {"answer": reply, "documents": [], "citations": [], "verified": None}

    def refuse(self, state: GraphState, config: RunnableConfig) -> GraphState:
        with _trace(config).span("refuse"):
            return {"answer": P.OUT_OF_SCOPE_REPLY, "documents": [], "citations": [], "verified": None}

    # ------------------------------------------------------------------ edges

    @staticmethod
    def _after_router(state: GraphState) -> Literal["retriever", "direct", "refuse"]:
        return {"retrieve": "retriever", "direct": "direct"}.get(state["route"], "refuse")  # type: ignore[return-value]

    def _after_answer(self, state: GraphState) -> Literal["self_check", "finalize"]:
        enabled = state.get("self_check")
        enabled = self.s.self_check_enabled if enabled is None else enabled
        return "self_check" if enabled else "finalize"

    @staticmethod
    def _after_check(state: GraphState) -> Literal["answer", "retriever", "finalize"]:
        # "abstain" and "finalize" both go to finalize, which reads the critique.
        return {"revise": "answer", "expand_search": "retriever"}.get(state["next_action"], "finalize")  # type: ignore[return-value]

    def _build(self):
        g = StateGraph(GraphState)
        g.add_node("router", self.router)
        g.add_node("retriever", self.retriever)
        g.add_node("answer", self.answer)
        g.add_node("self_check", self.self_check)
        g.add_node("finalize", self.finalize)
        g.add_node("direct", self.direct)
        g.add_node("refuse", self.refuse)

        g.add_edge(START, "router")
        g.add_conditional_edges("router", self._after_router, ["retriever", "direct", "refuse"])
        g.add_edge("retriever", "answer")
        g.add_conditional_edges("answer", self._after_answer, ["self_check", "finalize"])
        g.add_conditional_edges("self_check", self._after_check, ["answer", "retriever", "finalize"])
        g.add_edge("finalize", END)
        g.add_edge("direct", END)
        g.add_edge("refuse", END)
        return g.compile()

    # ------------------------------------------------------------------ public

    def ask(
        self,
        question: str,
        *,
        top_k: int | None = None,
        self_check: bool | None = None,
        trace: Trace | None = None,
    ) -> dict[str, Any]:
        trace = trace or Trace()
        init: GraphState = {"question": question, "revisions": 0, "expansions": 0, "critique": None}
        if top_k:
            init["top_k"] = top_k
        if self_check is not None:
            init["self_check"] = self_check
        # recursion_limit bounds the revise/expand loops even if config is misset.
        final: GraphState = self.app.invoke(init, config={"configurable": {"trace": trace}, "recursion_limit": 25})
        trace.finish()
        docs = final.get("documents", [])
        cited = sorted(set(final.get("citations", [])) | {int(n) for n in re.findall(r"\[(\d+)\]", final.get("answer", ""))})
        return {
            "answer": final.get("answer", ""),
            "route": final.get("route"),
            "verified": final.get("verified"),
            "insufficient_context": final.get("insufficient_context", False),
            "revisions": final.get("revisions", 0),
            "retrieval_expansions": final.get("expansions", 0),
            "citations": [
                {"index": i, **{k: docs[i - 1][k] for k in ("doc_id", "title", "chunk_id", "source", "score")},
                 "snippet": docs[i - 1]["text"][:300]}
                for i in cited
                if 1 <= i <= len(docs)
            ],
            "critique": final.get("critique"),
            "first_draft": final.get("first_draft"),
            "documents": docs,
        }
