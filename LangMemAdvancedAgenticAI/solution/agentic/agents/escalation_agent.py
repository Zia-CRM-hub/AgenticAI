"""Escalation agent: writes a structured handoff for human support and the customer-facing message."""
from agentic.config import get_llm
from agentic.schemas import EscalationSummary

PROMPT = """You are the Escalation agent of CultPass customer support. The AI team could not (or must not) resolve this
ticket. Prepare the handoff to a human agent.
Priority: P1 = critical/angry/safety/legal or blocked premium customer; P2 = urgent money or access issue; P3 = normal; P4 = low.
Team: billing, technical, account_security (blocked/unverified accounts, login takeover), customer_experience (complaints), general.
The customer message must be empathetic, honest (a human will follow up), and must NOT promise refunds or specific times.

Customer: {name} ({tier}); ticket channel {channel}; priority score {score}
Classification: {classification}
Why it is escalated: {reason}
Actions already attempted: {attempts}
Remembered about the customer: {memories}
Previous tickets: {past}
Transcript:
{history}"""


class EscalationAgent:
    name = "escalation_agent"

    def __init__(self):
        self.llm = get_llm().with_structured_output(EscalationSummary)

    def run(self, **ctx) -> EscalationSummary:
        return self.llm.invoke(PROMPT.format(**ctx))
