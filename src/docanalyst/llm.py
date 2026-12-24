"""LLM clients.

`GeminiLLM` calls Gemini on Vertex AI through the google-genai SDK with JSON-schema
constrained output. `FakeLLM` is a deterministic, rule-based stand-in so the whole
graph, API and eval harness run offline (tests, CI, local demo). Its answers are
extractive and its numbers are NOT representative of Gemini quality.

Every call reports token usage + latency to the active tracing span.
"""

from __future__ import annotations

import logging
import random
import re
import time
from typing import Any, Protocol, TypeVar

from pydantic import BaseModel

from . import textutil as tu
from .schemas import Critique, DraftAnswer, JudgeVerdict, RouteDecision
from .tracing import record_model_call, record_throttle

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLM(Protocol):
    def structured(
        self, *, task: str, model: str, system: str, prompt: str, schema: type[T], inputs: dict[str, Any]
    ) -> T: ...

    def text(self, *, task: str, model: str, system: str, prompt: str, inputs: dict[str, Any]) -> str: ...


# --------------------------------------------------------------------------- Gemini


class QuotaExhausted(RuntimeError):
    """Raised when the API's suggested retry delay means a daily quota is used up."""


class GeminiLLM:
    """Gemini via a google-genai client (Vertex AI or the Developer API; see genai_client.py)."""

    RETRYABLE = {429, 500, 502, 503, 504}

    def __init__(self, client: Any, max_attempts: int = 8):
        self._client = client
        self._max_attempts = max_attempts

    @staticmethod
    def _thinking(model: str, task: str):
        """Keep agent steps fast: they're short and schema-constrained. Judges keep default thinking."""
        from google.genai import types

        if task.startswith("judge"):
            return None
        if model.startswith("gemini-2.5") and "flash" in model:
            return types.ThinkingConfig(thinking_budget=0)
        if model.startswith("gemini-3") and "lite" not in model:
            return types.ThinkingConfig(thinking_level="low")  # Gemini 3 Flash can't fully disable thinking
        return None

    def _config(self, model: str, task: str, system: str, schema: type[BaseModel] | None, temperature: float):
        from google.genai import types

        kwargs: dict[str, Any] = {"system_instruction": system, "temperature": temperature}
        if schema is not None:
            kwargs["response_mime_type"] = "application/json"
            kwargs["response_schema"] = schema
        thinking = self._thinking(model, task)
        if thinking is not None:
            kwargs["thinking_config"] = thinking
        return types.GenerateContentConfig(**kwargs)

    @staticmethod
    def _retry_delay(e: Exception, attempt: int) -> float:
        # 429s carry a server-suggested delay ("retry in 23.4s" / retryDelay '23s'); honour it.
        m = re.search(r"retry(?:Delay'?:\s*'|\s+in\s+)([\d.]+)s", str(e), re.I)
        if m:
            return float(m.group(1)) + 1.0 + random.random()
        base = 20.0 if getattr(e, "code", None) == 429 else 2.0
        return min(90.0, base * 2 ** (attempt - 1)) + random.random()

    def _generate(self, model: str, task: str, system: str, prompt: str, schema: type[BaseModel] | None, temperature: float):
        from google.genai import errors

        config = self._config(model, task, system, schema, temperature)
        for attempt in range(1, self._max_attempts + 1):
            t0 = time.perf_counter()
            try:
                resp = self._client.models.generate_content(model=model, contents=prompt, config=config)
            except errors.APIError as e:
                if getattr(e, "code", None) in self.RETRYABLE and attempt < self._max_attempts:
                    delay = self._retry_delay(e, attempt)
                    if delay > 300:  # a daily quota, not a per-minute one: fail fast instead of sleeping for hours
                        raise QuotaExhausted(f"{model}: quota exhausted, server asks to retry in {delay / 3600:.1f}h") from e
                    logger.warning("Gemini %s error %s, retrying in %.1fs", model, e.code, delay)
                    time.sleep(delay)
                    # Failed attempt + backoff is quota/overload time, reported separately from latency.
                    record_throttle(time.perf_counter() - t0)
                    continue
                raise
            latency = time.perf_counter() - t0
            usage = resp.usage_metadata
            out_toks = (getattr(usage, "candidates_token_count", 0) or 0) + (
                getattr(usage, "thoughts_token_count", 0) or 0
            )
            record_model_call(model, "generate", getattr(usage, "prompt_token_count", 0) or 0, out_toks, latency)
            return resp
        raise RuntimeError("unreachable")

    def structured(self, *, task, model, system, prompt, schema, inputs, temperature: float = 0.0):
        resp = self._generate(model, task, system, prompt, schema, temperature)
        parsed = getattr(resp, "parsed", None)
        if isinstance(parsed, schema):
            return parsed
        text = (resp.text or "").strip()
        text = re.sub(r"^```(?:json)?|```$", "", text).strip()
        return schema.model_validate_json(text)

    def text(self, *, task, model, system, prompt, inputs, temperature: float = 0.3) -> str:
        return (self._generate(model, task, system, prompt, None, temperature).text or "").strip()


# --------------------------------------------------------------------------- Fake


_DIRECT = re.compile(r"^\s*(hi|hello|hey|thanks|thank you|good (morning|afternoon|evening))\b|what can you do|who are you", re.I)
_OUT_OF_SCOPE = re.compile(
    r"\b(poem|joke|recipe|weather|stock price|football|movie|song|python code|write (a|me) (story|song)|capital of)\b", re.I
)
_DECLINE = re.compile(
    r"(do not|does not|couldn't|could not|cannot) (contain|find|produce)|only help with|not (available|covered)", re.I
)


class FakeLLM:
    """Deterministic heuristic agents. Good enough to exercise every graph edge offline."""

    model_name = "fake"

    def _record(self, prompt: str, output: str) -> None:
        record_model_call("fake", "generate", len(prompt) // 4, len(output) // 4, 0.001)

    def structured(self, *, task, model, system, prompt, schema, inputs):
        handler = getattr(self, f"_{task}", None)
        if handler is None:
            raise ValueError(f"FakeLLM has no handler for task {task!r}")
        result = handler(**inputs)
        self._record(prompt, result.model_dump_json())
        return result

    def text(self, *, task, model, system, prompt, inputs) -> str:
        out = "Hi! I answer questions about the company's internal documents and cite my sources."
        self._record(prompt, out)
        return out

    # --- agents ---------------------------------------------------------

    def _router(self, question: str) -> RouteDecision:
        if _DIRECT.search(question):
            return RouteDecision(route="direct", search_query="", reason="greeting or meta question")
        if _OUT_OF_SCOPE.search(question):
            return RouteDecision(route="out_of_scope", search_query="", reason="unrelated to company documents")
        return RouteDecision(route="retrieve", search_query=question, reason="needs document lookup")

    def _answer(self, question: str, documents: list[dict], critique: dict | None = None, draft: str | None = None):
        q = tu.content_terms(question)
        scored: list[tuple[float, int, str]] = []
        for i, d in enumerate(documents, start=1):
            body = d["text"].split("\n", 1)[-1]  # skip the "Title > Section" chunk header
            for s in tu.sentences(body):
                score = tu.overlap(q, tu.content_terms(s))
                if score > 0:
                    scored.append((score, i, s))
        scored.sort(key=lambda x: -x[0])
        best = [x for x in scored if x[0] >= 0.3][:2]
        if not best:
            return DraftAnswer(answer="The provided documents do not contain this information.", citations=[], insufficient_context=True)
        answer = " ".join(f"{s.rstrip('.')}. [{i}]" for _, i, s in best)
        return DraftAnswer(answer=answer, citations=sorted({i for _, i, _ in best}), insufficient_context=False)

    def _critic(self, question: str, documents: list[dict], draft: str) -> Critique:
        context = tu.content_terms(" ".join(d["text"] for d in documents))
        unsupported = [
            s
            for s in tu.sentences(tu.strip_citations(draft))
            if not _DECLINE.search(s) and tu.overlap(tu.content_terms(s), context) < 0.8
        ]
        cited = {int(n) for n in re.findall(r"\[(\d+)\]", draft)}
        citations_valid = all(1 <= n <= len(documents) for n in cited)
        # A keyword heuristic can't tell "related text" from "the answer", so it trusts the drafter here.
        # Only a real model critic (Gemini) makes this judgement meaningfully.
        return Critique(
            sources_contain_answer=not _DECLINE.search(draft),
            faithful=not unsupported,
            answers_question=True,
            citations_valid=citations_valid,
            unsupported_claims=unsupported,
            needs_more_context=False,
            feedback="Remove claims not found in the sources." if unsupported else "",
        )

    def _judge_correctness(self, question: str, reference: str, answer: str) -> JudgeVerdict:
        ref_declines = bool(re.search(r"not (available|specified|covered|contain)", reference, re.I))
        ans_declines = bool(_DECLINE.search(answer))
        if ref_declines:
            return JudgeVerdict(score=1.0 if ans_declines else 0.0, reasoning="decline match")
        score = tu.f1(answer, reference)
        return JudgeVerdict(score=1.0 if score >= 0.35 else 0.5 if score >= 0.2 else 0.0, reasoning=f"token F1={score:.2f}")

    def _judge_faithfulness(self, context: str, answer: str) -> JudgeVerdict:
        ctx = tu.content_terms(context)
        sents = [s for s in tu.sentences(tu.strip_citations(answer)) if not _DECLINE.search(s)]
        if not sents:
            return JudgeVerdict(score=1.0, reasoning="no claims")
        ok = sum(tu.overlap(tu.content_terms(s), ctx) >= 0.8 for s in sents)
        return JudgeVerdict(score=ok / len(sents), reasoning=f"{ok}/{len(sents)} sentences grounded")
