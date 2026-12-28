"""Supervisor agent: deterministic, explainable routing from classification + ticket metadata."""
from typing import Dict, Tuple

from agentic.config import ESCALATE_PRIORITY

URGENCY_W = {"low": 1, "medium": 3, "high": 5, "critical": 7}
SENTIMENT_W = {"positive": 0, "neutral": 0, "negative": 1, "angry": 2}


class SupervisorAgent:
    name = "supervisor_agent"

    def priority_score(self, c: Dict, profile: Dict, channel: str, repeat_contacts: int, urgency_flag: str) -> float:
        urg = max(URGENCY_W[c["urgency"]], URGENCY_W.get(urgency_flag or "low", 1))
        score = urg + SENTIMENT_W[c["sentiment"]]
        score += 1 if profile.get("tier") == "premium" else 0          # premium customers get a bump
        score += 1.5 if repeat_contacts else 0                          # repeated contact on same topic
        score += 1 if channel == "social" else 0                        # public channel = reputational risk
        score += 1 if c["complexity"] == "high" else 0
        return round(score, 1)

    def route(self, state: Dict) -> Tuple[str, str]:
        """Return (route, reason). Routes: knowledge_agent | account_agent | escalation_agent."""
        c, profile = state["classification"], state.get("profile", {})
        if state.get("status") == "escalated":
            return "escalation_agent", "ticket already escalated: append follow-up for the human team"
        if not profile.get("found"):
            return "escalation_agent", "customer could not be verified in the CultPass system"
        if profile.get("is_blocked"):
            return "escalation_agent", "customer account is blocked: only a human may act (security policy)"
        if c["category"] == "complaint" or (c["category"] == "other" and c["confidence"] < 0.5):
            return "escalation_agent", f"category '{c['category']}' is handled by humans"
        if state["priority_score"] >= ESCALATE_PRIORITY and c["complexity"] == "high":
            return "escalation_agent", f"priority {state['priority_score']} >= {ESCALATE_PRIORITY} with high complexity"
        if c["requires_account_action"]:
            return "account_agent", "customer needs an action/lookup on their own account"
        return "knowledge_agent", "informational question answerable from the knowledge base"
