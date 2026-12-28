"""Pydantic schemas used for structured LLM output."""
from datetime import datetime
from typing import List, Literal

from pydantic import BaseModel, Field


class AnswerResponse(BaseModel):
    """Structured response for document Q&A."""

    question: str = Field(description="The original user question")
    answer: str = Field(description="The generated answer")
    sources: List[str] = Field(default_factory=list,
                               description="IDs of the documents used (e.g. 'FIN-001')")
    confidence: float = Field(ge=0.0, le=1.0,
                              description="Confidence score between 0 and 1")
    timestamp: datetime = Field(default_factory=datetime.now,
                                description="When the response was generated")


class UserIntent(BaseModel):
    """Structured result of intent classification."""

    intent_type: Literal["qa", "summarization", "calculation", "unknown"] = Field(
        description="The classified intent: qa, summarization, calculation or unknown")
    confidence: float = Field(ge=0.0, le=1.0,
                              description="Confidence in the classification (0-1)")
    reasoning: str = Field(description="Explanation for the classification")


class SummarizationResponse(BaseModel):
    """Structured response for document summarization."""

    original_length: int = Field(ge=0, description="Approximate length of the source text in characters")
    summary: str = Field(description="Concise summary of the document(s)")
    key_points: List[str] = Field(default_factory=list, description="Key points from the document(s)")
    document_ids: List[str] = Field(default_factory=list, description="IDs of the documents summarized")
    timestamp: datetime = Field(default_factory=datetime.now)


class CalculationResponse(BaseModel):
    """Structured response for calculations over document data."""

    expression: str = Field(description="The mathematical expression that was evaluated")
    result: str = Field(description="The result returned by the calculator tool")
    explanation: str = Field(description="Plain-language explanation of what was calculated and why")
    sources: List[str] = Field(default_factory=list, description="IDs of the documents the numbers came from")
    timestamp: datetime = Field(default_factory=datetime.now)


class UpdateMemoryResponse(BaseModel):
    """Structured result of the memory-update step."""

    summary: str = Field(description="Short summary of the conversation so far")
    document_ids: List[str] = Field(default_factory=list,
                                    description="IDs of documents currently being discussed")
