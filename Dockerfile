# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
WORKDIR /app
RUN pip install --no-cache-dir uv
COPY pyproject.toml README.md ./
COPY src ./src
RUN uv pip install --system --no-cache ".[otel]"

FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PORT=8080
WORKDIR /app
COPY --from=build /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=build /usr/local/bin /usr/local/bin
COPY data ./data
COPY eval ./eval
RUN useradd --uid 10001 --create-home app && chown -R app /app
USER app
EXPOSE 8080
# Cloud Run sets $PORT. One worker per container; Cloud Run scales out by instances.
CMD exec uvicorn docanalyst.api.main:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 75
