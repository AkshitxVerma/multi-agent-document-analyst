"""Per-request tracing: latency per step, tokens, tokens/sec and cost per request.

A `Trace` is created per request and handed to the graph through the LangGraph
run config. Each node opens a `span`; any LLM/embedding call made inside that
span records its usage against it through a context variable, so model clients
don't need the trace passed to them explicitly.

The summary is (a) returned in the API response when asked for, (b) emitted as
one structured JSON log line per request (Cloud Logging parses it, so you can
build log-based metrics or sink it to BigQuery), and (c) optionally mirrored to
Cloud Trace through OpenTelemetry.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator

logger = logging.getLogger("docanalyst.trace")

# USD per 1M tokens: (input, output). Prices change; override with the
# MODEL_PRICING_JSON env var, e.g. '{"gemini-2.5-flash": [0.30, 2.50]}'.
# Matching is longest-prefix on the model id.
DEFAULT_PRICING: dict[str, tuple[float, float]] = {
    # Gemini Developer API paid tier, checked 2026-11-17 (aistudio.google.com/docs/pricing).
    "gemini-3-flash-preview": (0.50, 3.00),
    "gemini-3.1-flash-lite": (0.25, 1.50),
    "gemini-3.1-pro-preview": (2.00, 12.00),
    "gemini-3.8-flash": (0.75, 3.75),  # rises to 1.50 / 7.50 on 2027-01-01
    "gemini-embedding-001": (0.15, 0.0),
    # Older Vertex AI list prices.
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.0-flash": (0.15, 0.60),
    "text-embedding": (0.025, 0.0),  # embeddings bill on input only (approximation)
    "fake": (0.0, 0.0),
}


def _load_pricing() -> dict[str, tuple[float, float]]:
    pricing = dict(DEFAULT_PRICING)
    raw = os.environ.get("MODEL_PRICING_JSON")
    if raw:
        for model, (inp, out) in json.loads(raw).items():
            pricing[model] = (float(inp), float(out))
    return pricing


_PRICING = _load_pricing()


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    match = max((p for p in _PRICING if model.startswith(p)), key=len, default=None)
    if match is None:
        return 0.0
    inp, out = _PRICING[match]
    return (input_tokens * inp + output_tokens * out) / 1_000_000


@dataclass
class ModelCall:
    model: str
    kind: str  # "generate" | "embed"
    input_tokens: int
    output_tokens: int
    latency_s: float

    @property
    def cost_usd(self) -> float:
        return cost_usd(self.model, self.input_tokens, self.output_tokens)


@dataclass
class Span:
    name: str
    start: float
    end: float | None = None
    calls: list[ModelCall] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    throttle_s: float = 0.0  # time lost to rate-limit/overload retries + backoff

    @property
    def latency_ms(self) -> float:
        """Wall time of the step minus rate-limit/overload retry time (reported separately)."""
        return ((self.end or time.perf_counter()) - self.start - self.throttle_s) * 1000

    @property
    def input_tokens(self) -> int:
        return sum(c.input_tokens for c in self.calls)

    @property
    def output_tokens(self) -> int:
        return sum(c.output_tokens for c in self.calls)

    @property
    def cost_usd(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    @property
    def tokens_per_sec(self) -> float | None:
        """Output tokens per second of generation time (decode throughput)."""
        gen = [c for c in self.calls if c.kind == "generate"]
        secs = sum(c.latency_s for c in gen)
        toks = sum(c.output_tokens for c in gen)
        return round(toks / secs, 1) if secs > 0 and toks > 0 else None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "latency_ms": round(self.latency_ms, 1),
            "model_calls": len(self.calls),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "tokens_per_sec": self.tokens_per_sec,
            "cost_usd": round(self.cost_usd, 6),
            **({"throttle_ms": round(self.throttle_s * 1000, 1)} if self.throttle_s else {}),
            **({"attrs": self.attrs} if self.attrs else {}),
        }


_current_span: ContextVar[Span | None] = ContextVar("docanalyst_current_span", default=None)


def record_model_call(model: str, kind: str, input_tokens: int, output_tokens: int, latency_s: float) -> None:
    """Attach a model call to whichever span is active (no-op outside a trace)."""
    span = _current_span.get()
    if span is not None:
        span.calls.append(ModelCall(model, kind, int(input_tokens or 0), int(output_tokens or 0), latency_s))


def record_throttle(seconds: float) -> None:
    span = _current_span.get()
    if span is not None:
        span.throttle_s += seconds


def set_span_attr(key: str, value: Any) -> None:
    span = _current_span.get()
    if span is not None:
        span.attrs[key] = value


class Trace:
    def __init__(self, request_id: str | None = None, cloud_trace_context: str | None = None):
        self.request_id = request_id or uuid.uuid4().hex
        self.cloud_trace_context = cloud_trace_context
        self.start = time.perf_counter()
        self.end: float | None = None
        self.spans: list[Span] = []
        self._otel = _otel_tracer()

    @contextmanager
    def span(self, name: str, **attrs: Any) -> Iterator[Span]:
        s = Span(name=name, start=time.perf_counter(), attrs=dict(attrs))
        self.spans.append(s)
        token = _current_span.set(s)
        otel_cm = self._otel.start_as_current_span(name) if self._otel else None
        otel_span = otel_cm.__enter__() if otel_cm else None
        try:
            yield s
        finally:
            s.end = time.perf_counter()
            _current_span.reset(token)
            if otel_cm:
                for k, v in s.to_dict().items():
                    if isinstance(v, (int, float, str)):
                        otel_span.set_attribute(f"docanalyst.{k}", v)
                otel_cm.__exit__(None, None, None)

    def finish(self) -> None:
        if self.end is None:
            self.end = time.perf_counter()

    def summary(self, upto: int | None = None) -> dict[str, Any]:
        """Summary of the whole request, or of only the first `upto` spans (used by the eval to cost
        the self-check-OFF variant, which is exactly the prefix router -> retriever -> answer)."""
        self.finish()
        spans = self.spans if upto is None else self.spans[:upto]
        steps = [s.to_dict() for s in spans]
        all_calls = [c for s in spans for c in s.calls]
        gen = [c for c in all_calls if c.kind == "generate"]
        gen_secs = sum(c.latency_s for c in gen)
        gen_out = sum(c.output_tokens for c in gen)
        per_step: dict[str, float] = {}
        for s in steps:
            per_step[s["name"]] = round(per_step.get(s["name"], 0.0) + s["latency_ms"], 1)
        return {
            "request_id": self.request_id,
            "total_latency_ms": round(
                (self.end - self.start - sum(s.throttle_s for s in self.spans)) * 1000
                if upto is None else sum(st["latency_ms"] for st in steps), 1),
            "throttle_ms": round(sum(s.throttle_s for s in spans) * 1000, 1),
            "latency_ms_by_step": per_step,
            "input_tokens": sum(c.input_tokens for c in all_calls),
            "output_tokens": sum(c.output_tokens for c in all_calls),
            "tokens_per_sec": round(gen_out / gen_secs, 1) if gen_secs > 0 and gen_out > 0 else None,
            "model_calls": len(all_calls),
            "cost_usd": round(sum(c.cost_usd for c in all_calls), 6),
            "steps": steps,
        }

    def emit_log(self, **extra: Any) -> dict[str, Any]:
        """Write one structured log line (Cloud Logging reads JSON from stdout)."""
        payload: dict[str, Any] = {
            "severity": "INFO",
            "message": "docanalyst.request",
            "trace_summary": self.summary(),
            **extra,
        }
        project = os.environ.get("GOOGLE_CLOUD_PROJECT")
        if self.cloud_trace_context and project:
            trace_id = self.cloud_trace_context.split("/")[0]
            payload["logging.googleapis.com/trace"] = f"projects/{project}/traces/{trace_id}"
        if os.environ.get("STRUCTURED_LOGS", "true").lower() == "true":
            print(json.dumps(payload, default=str), file=sys.stdout, flush=True)
        return payload


_OTEL_TRACER: Any = None
_OTEL_INIT = False


def _otel_tracer() -> Any:
    """Lazily set up OpenTelemetry -> Cloud Trace when ENABLE_CLOUD_TRACE=true."""
    global _OTEL_TRACER, _OTEL_INIT
    if _OTEL_INIT:
        return _OTEL_TRACER
    _OTEL_INIT = True
    if os.environ.get("ENABLE_CLOUD_TRACE", "false").lower() != "true":
        return None
    try:
        from opentelemetry import trace as otel_trace
        from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor

        provider = TracerProvider()
        provider.add_span_processor(BatchSpanProcessor(CloudTraceSpanExporter()))
        otel_trace.set_tracer_provider(provider)
        _OTEL_TRACER = otel_trace.get_tracer("docanalyst")
    except ImportError:
        logger.warning("ENABLE_CLOUD_TRACE=true but the 'otel' extra is not installed; skipping Cloud Trace export")
    return _OTEL_TRACER
