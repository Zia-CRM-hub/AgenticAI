"""Pydantic schemas for structured agent outputs."""
from typing import List, Literal, Optional

from pydantic import BaseModel, Field

Category = Literal["login_access", "billing_payment", "subscription", "reservations", "experiences_info",
                   "technical_issue", "account_management", "complaint", "other"]


class TicketClassification(BaseModel):
    category: Category = Field(description="Main topic of the ticket")
    urgency: Literal["low", "medium", "high", "critical"] = Field(description="How time-sensitive the issue is")
    sentiment: Literal["positive", "neutral", "negative", "angry"]
    complexity: Literal["low", "medium", "high"] = Field(description="low=single FAQ-style question; high=multi-issue, legal, safety or needs judgment")
    requires_account_action: bool = Field(description="True if the customer wants something done on their account (cancel, pause, refund, look up their own data)")
    confidence: float = Field(ge=0, le=1, description="Confidence in this classification")
    reasoning: str = Field(description="One sentence")


class ResolverOutput(BaseModel):
    can_answer: bool = Field(description="True only if the provided articles contain the answer")
    answer: str = Field(description="Customer-facing reply based ONLY on the articles; empty if can_answer is false")
    confidence: float = Field(ge=0, le=1, description="How well the articles answer the question")
    article_ids: List[str] = Field(default_factory=list, description="IDs of the articles used")


class AccountResult(BaseModel):
    resolved: bool = Field(description="True if the request was fully handled")
    needs_human: bool = Field(description="True if a human must review/continue (policy limit, ambiguity, tool failure)")
    reply: str = Field(description="Customer-facing message describing what was done or why not")
    reason: str = Field(description="Internal note: why resolved or why a human is needed")
    confidence: float = Field(ge=0, le=1)


class EscalationSummary(BaseModel):
    summary: str = Field(description="3-4 sentence handoff summary for the human agent")
    reason: str = Field(description="Why the AI could not resolve this")
    priority: Literal["P1", "P2", "P3", "P4"]
    team: Literal["billing", "technical", "account_security", "customer_experience", "general"]
    suggested_next_steps: List[str]
    customer_message: str = Field(description="Empathetic message telling the customer a human will follow up; no promises on timing beyond 'soon'")
