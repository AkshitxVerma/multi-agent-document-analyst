.PHONY: install test demo-ingest demo-ask serve eval eval-compare setup-gcp provision-index deploy

PY ?= .venv/bin/python
BIN ?= .venv/bin

install:
	uv venv --python 3.12 .venv && uv pip install --python $(PY) -e ".[dev,otel]"

test:
	$(PY) -m pytest -q

# ---- offline demo (BACKEND=fake: no cloud calls) ----
demo-ingest:
	BACKEND=fake $(BIN)/docanalyst ingest data/sample_docs

demo-ask:
	BACKEND=fake $(BIN)/docanalyst ask "What is the nightly hotel cap in London?"

serve:
	$(BIN)/uvicorn docanalyst.api.main:app --reload --port 8080

# ---- evaluation (uses whatever BACKEND is set; use vertex for real numbers) ----
eval:
	$(BIN)/docanalyst eval

eval-compare:
	$(BIN)/docanalyst eval --compare

# ---- Google Cloud ----
setup-gcp:
	bash deploy/setup_gcp.sh

provision-index:
	BACKEND=vertex $(BIN)/docanalyst provision-index

deploy:
	bash deploy/deploy.sh
