# Multi-Agent Document Analyst on Google Cloud

A question-answering service over enterprise documents. A **LangGraph** agent graph (router → retriever → answer → self-check) runs on **Gemini (Vertex AI)**, retrieves from a managed **Vertex AI Vector Search** index, critiques its own drafts before replying, and is served as an authenticated **FastAPI** endpoint on **Cloud Run**. An evaluation harness and per-request tracing measure faithfulness, latency per step, tokens/sec and cost per request.

```
                    ┌──────────► direct ───────────────────────────┐
    START ─► router ┼──────────► refuse ───────────────────────────┤
                    └─► retriever ─► answer ─► self_check ─► finalize ─► END
                           ▲           ▲            │
                           │           └─ revise ───┤  critique failed, revisions left
                           └──── expand_search ─────┘  critic says context is incomplete
```

| Agent | Job | Output (JSON-schema enforced) |
|---|---|---|
| **router** | Picks `retrieve` / `direct` / `out_of_scope`; rewrites the question into a search query | `RouteDecision` |
| **retriever** | Embeds the query (`text-embedding-005`, `RETRIEVAL_QUERY`), ANN search in Vector Search, fetches chunk text from Firestore, merges results for rewritten + raw query | top-k chunks |
| **answer** | Drafts an answer only from numbered sources, with inline `[n]` citations; flags insufficient context | `DraftAnswer` |
| **self_check** | First decides whether the sources contain the answer at all, then fact-checks the draft claim by claim: faithful? answers the question? citations valid? | `Critique` |
| **revise** | Re-drafts using the critic's feedback and list of unsupported claims (bounded by `MAX_REVISIONS`) | `DraftAnswer` |
| **expand_search** | If the critic says the context is on-topic but incomplete, re-retrieves with 2× k (bounded by `MAX_RETRIEVAL_EXPANSIONS`) | chunks |
| **finalize** | Ships verified answers; if still unfaithful after all revisions, **abstains** instead of returning ungrounded claims | — |

![CI](https://github.com/AkshitxVerma/multi-agent-document-analyst/actions/workflows/ci.yml/badge.svg)

## Measured results

59 labelled questions over the six sample documents, answered by `gemini-3.1-flash-lite` and scored by `gemini-3.5-flash-lite`:

| Metric | First draft | With self-check |
|---|---|---|
| Correct answers | 96.6% | 95.8% |
| Declined when the documents had no answer | 100% | 100% |
| Claims supported by the sources | 98.2% | 98.2% |
| Median response time | 5.9 s | 9.3 s |
| Cost per question | $0.0003 | $0.0006 |

**The self-check did not pay for itself here.** It doubled the cost, added 3.4 seconds and changed almost nothing, because the first drafts were already accurate on a small, clean set of documents. It would need a harder document set to show whether it helps.

Read these numbers with care: the test is small, another AI model did the scoring, and the run used the free Gemini API with a local search index, not the Google Cloud deployment described below. The full report is in [`docs/evaluation.md`](docs/evaluation.md).

## Repository layout

```
src/docanalyst/
  graph.py          LangGraph state machine (nodes, conditional edges, bounded loops)
  llm.py            GeminiLLM (Vertex AI, structured output, retries) + FakeLLM (offline)
  embeddings.py     Vertex text embeddings + offline hashing embedder
  vectorstore.py    Vertex AI Vector Search + Firestore payloads; local numpy store
  ingest.py         load (dir / gs://, md/txt/pdf) → heading-aware chunking → embed → upsert
  tracing.py        per-request spans: latency per step, tokens, tokens/sec, cost; Cloud Logging + Cloud Trace
  evaluation.py     labelled eval: correctness, faithfulness, retrieval hit rate, latency, cost; A/B compare
  api/main.py       FastAPI app (POST /v1/ask, GET /healthz)
  api/auth.py       Google ID token or API key verification (behind Cloud Run IAM)
  prompts.py, schemas.py, config.py, factory.py, cli.py
data/sample_docs/   6 fictional enterprise policies/runbooks (demo corpus)
eval/dataset.jsonl  59 labelled questions (factual, multi-hop, unanswerable, out-of-scope, direct)
deploy/             setup_gcp.sh, deploy.sh;  cloudbuild.yaml for CI/CD
docs/evaluation.md  full report of the measured run
tests/              graph paths, revision/expansion loops, auth, API, eval harness (offline)
```

## Quick start (offline, no GCP needed)

`BACKEND=fake` swaps in deterministic heuristic agents and a hashing embedder. Use it to run the whole graph, API, tests and eval harness locally. Its answers are simple extractive ones, and **its metrics say nothing about Gemini quality**.

```bash
make install                 # uv venv (Python 3.12) + deps
make test                    # 17 tests
make demo-ingest             # index data/sample_docs into .index/local_index.json
make demo-ask
BACKEND=fake make serve      # http://localhost:8080/docs
curl -s localhost:8080/v1/ask -H 'content-type: application/json' \
  -d '{"question":"How many volunteering days do employees get?"}' | jq .
```

## Run on Gemini with just an API key

You can evaluate the agents on real Gemini without a GCP project. This uses the Gemini Developer API and keeps the search index local, which skips the Vector Search setup and its per-hour cost. The serving architecture on Cloud Run still uses Vertex AI.

```bash
export GEMINI_API_KEY=...            # from AI Studio; never commit it
export BACKEND=gemini_api LOCAL_INDEX_PATH=.index/gemini_index.json \
       EMBEDDING_MODEL=gemini-embedding-001 EMBEDDING_DIM=768 \
       ROUTER_MODEL=gemini-3.1-flash-lite ANSWER_MODEL=gemini-3.1-flash-lite CRITIC_MODEL=gemini-3.1-flash-lite \
       JUDGE_MODEL=gemini-3-flash-preview
.venv/bin/docanalyst ingest data/sample_docs
.venv/bin/docanalyst eval --compare --concurrency 2 --progress eval/results/progress_gemini.jsonl
```

`--progress` runs each question with self-check off and on back to back, and saves after every result. If a free-tier daily quota stops the run, re-running the same command resumes it. The report compares only questions that finished in both modes. Latency excludes time spent waiting on rate-limit retries; that time is reported separately as `throttle_ms`.

On the free tier, Pro models have a quota of 0, so the judge is the strongest Flash model that responds. That judge is still a different model from the one answering.

## Deploy on Google Cloud

Prerequisites: `gcloud` CLI, a project with billing, and `gcloud auth application-default login`.

```bash
cp .env.example .env         # set GOOGLE_CLOUD_PROJECT etc.
set -a; source .env; set +a

make setup-gcp               # APIs, Artifact Registry, Firestore, runtime SA + IAM roles
make provision-index         # Vector Search index (768-d, dot product, STREAM_UPDATE) + public endpoint
                             # ~20–40 min; paste the printed VECTOR_* ids into .env and re-source it
BACKEND=vertex .venv/bin/docanalyst ingest data/sample_docs     # or gs://bucket/prefix/
make deploy                  # Cloud Build → Cloud Run (--no-allow-unauthenticated) + ingest Cloud Run Job
```

Call it:

```bash
URL=$(gcloud run services describe docanalyst --region $GOOGLE_CLOUD_LOCATION --format 'value(status.url)')
curl -s -X POST "$URL/v1/ask" \
  -H "Authorization: Bearer $(gcloud auth print-identity-token --audiences=$URL)" \
  -H 'content-type: application/json' \
  -d '{"question":"We want a USD 60,000 SaaS tool that processes shipment manifests. What approvals do we need?"}' | jq .
```

> **Cost note:** a deployed Vector Search index endpoint bills per node-hour even when idle. Undeploy it when you're not using it (`gcloud ai index-endpoints undeploy-index ...`).

### Authentication

There are two layers:

1. **Cloud Run IAM.** The service is deployed with `--no-allow-unauthenticated`, so only principals with `roles/run.invoker` reach the container.
2. **App-level check** (`AUTH_MODE`):
   - `google_id_token` (default in deploy): verifies the Google-signed ID token. The audience is the service URL. You can restrict access with `ALLOWED_DOMAIN` / `ALLOWED_EMAILS`.
   - `api_key`: `X-API-Key` is checked against `API_KEYS`. In production, mount these from Secret Manager with `--set-secrets API_KEYS=docanalyst-api-keys:latest`.

### CI/CD

`cloudbuild.yaml` runs tests, builds, pushes and deploys. Create a trigger on `main` and set `_VECTOR_INDEX_ID` / `_VECTOR_INDEX_ENDPOINT_ID`. The Cloud Build service account needs `roles/run.admin` and `roles/iam.serviceAccountUser` on the runtime SA.

## API

`POST /v1/ask`

```json
{ "question": "...", "top_k": 5, "self_check": true, "include_trace": true, "include_documents": false }
```

Response (abridged; the numbers are illustrative, not measured):

```json
{
  "request_id": "9f1c…",
  "answer": "The nightly hotel cap in tier-1 cities, including London, is USD 250 excluding taxes [1].",
  "route": "retrieve",
  "verified": true,
  "revisions": 0,
  "citations": [{ "index": 1, "doc_id": "travel_expense_policy", "title": "Travel and Expense Policy", "score": 0.81, "snippet": "…" }],
  "critique": { "faithful": true, "answers_question": true, "citations_valid": true, "unsupported_claims": [] },
  "trace": {
    "total_latency_ms": 2140.3,
    "latency_ms_by_step": { "router": 410.2, "retriever": 220.5, "answer": 890.1, "self_check": 615.7, "finalize": 0.1 },
    "input_tokens": 3120, "output_tokens": 241, "tokens_per_sec": 128.4, "cost_usd": 0.001539
  }
}
```

`verified`: `true` means the answer passed self-check; `false` means it failed after max revisions; `null` means it wasn't checked (self-check disabled, or the direct/refuse routes).

## Observability

- **Per request:** each graph node runs inside a span. Every Gemini or embedding call made in that span records input/output tokens (including thinking tokens) and latency. From these the service reports total and per-step latency, decode tokens/sec, and cost. Cost comes from a pricing table in `tracing.py`, which you can override with `MODEL_PRICING_JSON`. Check prices against the current Vertex AI pricing page.
- **Cloud Logging:** the service writes one structured JSON line per request (`message="docanalyst.request"`), correlated with the Cloud Run request trace. You can build log-based metrics (p50/p95 latency, cost) from these lines, or sink them to BigQuery for dashboards.
- **Cloud Trace:** set `ENABLE_CLOUD_TRACE=true` to export node spans through OpenTelemetry.

## Evaluation

`eval/dataset.jsonl` holds 59 hand-labelled questions over the sample corpus:

| Category | n | What it tests |
|---|---|---|
| factual | 25 | single-fact lookup with exact numbers |
| multi_hop | 18 | combining conditions or arithmetic within or across documents |
| unanswerable | 12 | in-domain questions the corpus doesn't answer but has related text for (the system must decline) |
| out_of_scope | 2 | router refusals |
| direct | 2 | greetings / capability questions |

Metrics are **refusal accuracy** on unanswerable questions, **correctness** (LLM judge vs reference: 0 / 0.5 / 1), **faithfulness** (LLM judge: share of answer claims supported by the retrieved context), **retrieval hit rate**, **route accuracy**, **verified rate**, **p50/p95 latency**, **per-step latency**, **tokens/sec** and **cost per request**.

```bash
BACKEND=vertex .venv/bin/docanalyst eval --compare      # self-check OFF vs ON, prints a Δ table
BACKEND=vertex .venv/bin/docanalyst eval --self-check on --concurrency 1   # cleaner latency numbers
```

Reports go to `eval/results/eval_<timestamp>.{md,json}`, with per-question rows for error analysis. The judge defaults to `gemini-2.5-pro` (`JUDGE_MODEL`), a different model from the one that answers. For a fair A/B comparison, change one knob at a time: `SELF_CHECK_ENABLED`, `TOP_K`, `ANSWER_MODEL`, `CHUNK_SIZE` (re-ingest after changing it), or `MAX_REVISIONS`.

## Configuration

All settings are environment variables; see `.env.example` and `config.py`. The main ones are `BACKEND`, `ROUTER_MODEL` / `ANSWER_MODEL` / `CRITIC_MODEL` / `JUDGE_MODEL`, `TOP_K`, `SELF_CHECK_ENABLED`, `MAX_REVISIONS`, `MAX_RETRIEVAL_EXPANSIONS` and `AUTH_MODE`. Model IDs are configurable because Gemini versions change; check Vertex AI Model Garden for current ones.

## Design notes

- **Structured outputs everywhere.** Every agent returns a Pydantic schema enforced through Gemini's `response_schema`, so routing and loop decisions never depend on parsing free text.
- **Bounded loops.** Revisions and search expansions have explicit caps, and LangGraph's `recursion_limit` is a second guard.
- **Abstain over hallucinate.** If the critic finds the sources don't contain the answer, the graph declines immediately (rewording can't add missing evidence), after at most one wider search. If an answer is still unsupported or off-topic after the last revision, it also declines.
- **Offline critic limitation.** The keyword-based fake critic can't judge whether the sources contain the answer, so offline runs show no self-check gain on unanswerable questions. Measure that with Gemini.
- **Thinking disabled on Flash steps.** Router, answer and critic calls are short and schema-constrained, so `thinking_budget=0` cuts latency and cost. Re-enable it if multi-hop quality needs it.
- **Vector Search + Firestore.** Vector Search stores only vectors and ids, and Firestore holds chunk text and metadata keyed by the same id. Each datapoint is tagged with a `doc_id` restrict, so you can add per-document filtering or ACLs later.
