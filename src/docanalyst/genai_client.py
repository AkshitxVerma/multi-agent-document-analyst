"""One place that builds the google-genai client.

- BACKEND=vertex: Gemini on Vertex AI with Application Default Credentials (Cloud Run service account).
- BACKEND=gemini_api: Gemini Developer API with an API key from GEMINI_API_KEY (or GOOGLE_API_KEY).
  Useful for running the eval without a GCP project. The key is read from the environment only;
  never commit it.
"""

from __future__ import annotations

import os

from .config import Settings


def make_genai_client(s: Settings):
    from google import genai

    if s.backend == "gemini_api":
        key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        if not key:
            raise ValueError("BACKEND=gemini_api needs GEMINI_API_KEY (or GOOGLE_API_KEY) in the environment")
        return genai.Client(api_key=key)
    return genai.Client(vertexai=True, project=s.project, location=s.location)
