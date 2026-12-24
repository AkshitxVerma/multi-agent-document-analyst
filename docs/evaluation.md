# Evaluation report

- dataset: `eval/dataset.jsonl` (59 questions)
- backend: `gemini_api` · answer model: `gemini-3.1-flash-lite` · judge: `gemini-3.5-flash-lite`
- run at: 2026-11-17T18:24:59Z
- note: Gemini Developer API free tier. Agents (router/answer/self-check): gemini-3.1-flash-lite; judge: gemini-3.5-flash-lite; embeddings: gemini-embedding-001 with local exact search (not Vertex Vector Search). Paired design: each question runs once with self-check on; the OFF arm is that run's first draft, so both arms start from the identical draft. Latency excludes rate-limit retry time, but free-tier queueing makes it unrepresentative.

| Metric | self-check OFF | self-check ON | Δ |
|---|---|---|---|
| Correctness (all) | 96.6% | 95.8% | -0.8 pp |
| Correctness (answerable) | 95.3% | 94.2% | -1.2 pp |
| Refusal accuracy (unanswerable) | 100.0% | 100.0% | +0.0 pp |
| Faithfulness | 98.2% | 98.2% | +0.0 pp |
| Retrieval hit rate | 100.0% | 100.0% | +0.0 pp |
| Route accuracy | 100.0% | 100.0% | +0.0 pp |
| Verified by self-check | – | 100.0% | – |
| p50 latency (ms) | 5,922.0 | 9,300.3 | +57.0% |
| p95 latency (ms) | 25,240.5 | 39,990.4 | +58.4% |
| Output tokens/sec | 20.7 | 21.5 | +3.9% |
| Cost / request (USD) | 0.000300 | 0.000600 | +100.0% |

## self-check OFF: step latency p50 (ms)

- router: 2056.3
- retriever: 525.3
- answer: 2049.3
- refuse: 0.0
- direct: 8096.4

## self-check OFF: by category

| Category | n | Correctness | Faithfulness |
|---|---|---|---|
| direct | 2 | 100.0% | – |
| factual | 25 | 96.0% | 100.0% |
| multi_hop | 18 | 94.4% | 94.4% |
| out_of_scope | 2 | 100.0% | – |
| unanswerable | 12 | 100.0% | 100.0% |

## self-check ON: step latency p50 (ms)

- router: 2056.3
- retriever: 525.3
- answer: 2049.3
- self_check: 1743.9
- finalize: 0.0
- refuse: 0.0
- direct: 8096.4
- revise: 3140.4

## self-check ON: by category

| Category | n | Correctness | Faithfulness |
|---|---|---|---|
| direct | 2 | 100.0% | – |
| factual | 25 | 96.0% | 100.0% |
| multi_hop | 18 | 91.7% | 94.4% |
| out_of_scope | 2 | 100.0% | – |
| unanswerable | 12 | 100.0% | 100.0% |
