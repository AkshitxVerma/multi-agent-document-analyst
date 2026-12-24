"""Structured outputs each agent must return (enforced via Gemini response_schema)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class RouteDecision(BaseModel):
    route: Literal["retrieve", "direct", "out_of_scope"] = Field(
        description="retrieve: needs the document corpus; direct: greeting/meta question about the assistant; "
        "out_of_scope: unrelated to enterprise documents or disallowed."
    )
    search_query: str = Field(description="Standalone, keyword-rich search query for the corpus ('' if not retrieving).")
    reason: str = Field(description="One short sentence explaining the decision.")


class DraftAnswer(BaseModel):
    answer: str = Field(description="The answer, with inline citations like [1], [2] that refer to numbered sources.")
    citations: list[int] = Field(description="Source numbers actually used in the answer.")
    insufficient_context: bool = Field(description="True if the sources do not contain the answer.")


class Critique(BaseModel):
    sources_contain_answer: bool = Field(
        description="The sources contain the specific information the question asks for (not just related text)."
    )
    faithful: bool = Field(description="Every factual claim in the draft is supported by the sources.")
    answers_question: bool = Field(description="The draft directly answers what was asked.")
    citations_valid: bool = Field(description="Each citation points to a source that supports the cited claim.")
    unsupported_claims: list[str] = Field(description="Claims not supported by the sources (verbatim from the draft).")
    needs_more_context: bool = Field(
        description="True if the sources look incomplete and a broader search could find the missing information."
    )
    feedback: str = Field(description="Concrete instructions to fix the draft ('' if it passes).")

    def passed(self, draft_declined: bool) -> bool:
        """A substantive draft passes only if the sources actually answer the question and the draft is
        faithful, on-topic and correctly cited. A decline passes only if the sources really lack the answer."""
        if draft_declined:
            return self.faithful and not self.sources_contain_answer
        return self.sources_contain_answer and self.faithful and self.answers_question and self.citations_valid


class JudgeVerdict(BaseModel):
    """Used by the offline evaluator, not the serving path."""

    score: float = Field(description="Score between 0 and 1.")
    reasoning: str = Field(description="Brief justification.")
