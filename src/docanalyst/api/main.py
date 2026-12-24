"""FastAPI service (Cloud Run entrypoint: `uvicorn docanalyst.api.main:app`)."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

from .. import __version__
from ..config import get_settings
from ..factory import build_graph
from ..graph import DocAnalystGraph
from ..tracing import Trace
from .auth import Principal, require_auth

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
logger = logging.getLogger("docanalyst.api")


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int | None = Field(default=None, ge=1, le=50)
    self_check: bool | None = Field(default=None, description="Override SELF_CHECK_ENABLED for this request.")
    include_trace: bool = True
    include_documents: bool = False


class Citation(BaseModel):
    index: int
    doc_id: str
    title: str
    chunk_id: str
    source: str
    score: float
    snippet: str


class AskResponse(BaseModel):
    request_id: str
    answer: str
    route: str | None
    verified: bool | None = Field(description="True: passed self-check; False: failed after max revisions; null: not checked.")
    revisions: int
    retrieval_expansions: int
    citations: list[Citation]
    critique: dict[str, Any] | None = None
    documents: list[dict[str, Any]] | None = None
    trace: dict[str, Any] | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    s = get_settings()
    app.state.graph = build_graph(s)
    logger.info("docanalyst %s ready (backend=%s, store=%s, auth=%s)", __version__, s.backend, s.resolved_vector_store, s.auth_mode)
    yield


app = FastAPI(title="Multi-Agent Document Analyst", version=__version__, lifespan=lifespan)


def get_graph(request: Request) -> DocAnalystGraph:
    return request.app.state.graph


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.post("/v1/ask", response_model=AskResponse, response_model_exclude_none=True)
async def ask(
    body: AskRequest,
    request: Request,
    principal: Principal = Depends(require_auth),
    graph: DocAnalystGraph = Depends(get_graph),
) -> AskResponse:
    trace = Trace(cloud_trace_context=request.headers.get("x-cloud-trace-context"))
    try:
        # The graph is synchronous (blocking SDK calls); keep the event loop free.
        result = await run_in_threadpool(
            graph.ask, body.question, top_k=body.top_k, self_check=body.self_check, trace=trace
        )
    except Exception as e:  # surface as 502: upstream model / index failure
        trace.emit_log(severity="ERROR", error=repr(e), principal=principal.subject)
        logger.exception("ask failed")
        raise HTTPException(502, f"upstream error ({trace.request_id})") from e
    trace.emit_log(
        principal=principal.subject,
        route=result["route"],
        verified=result["verified"],
        revisions=result["revisions"],
        n_citations=len(result["citations"]),
    )
    return AskResponse(
        request_id=trace.request_id,
        answer=result["answer"],
        route=result["route"],
        verified=result["verified"],
        revisions=result["revisions"],
        retrieval_expansions=result["retrieval_expansions"],
        citations=[Citation(**c) for c in result["citations"]],
        critique=result["critique"],
        documents=result["documents"] if body.include_documents else None,
        trace=trace.summary() if body.include_trace else None,
    )
