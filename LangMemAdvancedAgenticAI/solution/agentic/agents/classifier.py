from agentic.config import get_llm
from agentic.schemas import TicketClassification

PROMPT = """You are the Classifier agent of a customer-support system for CultPass (a subscription app for cultural experiences).
Classify the customer's LATEST message (use earlier messages only to resolve follow-ups like "and the refund?").
Categories: login_access, billing_payment, subscription, reservations, experiences_info, technical_issue,
account_management, complaint (angry/formal complaints, threats, legal, safety), other (off-topic).
Urgency: critical = locked out/charged wrongly and time-critical, or safety/legal; high = blocking issue today;
medium = normal request; low = general question. Complexity: low = one FAQ-style question; medium = needs account data;
high = multi-issue, legal/safety, or needs human judgment.
requires_account_action = TRUE only when the customer asks support to look up or change THEIR OWN account records
(e.g. "how many credits do I have", "cancel my reservation", "pause my subscription", "refund my payment").
A question about HOW to do something ("how do I pause/cancel/get a refund...", "can I ...", "what happens if ...") is informational = FALSE;
only an instruction or request that support do it for them ("please pause my subscription", "cancel my reservation") is TRUE.
FALSE for how-to/policy/informational questions that an FAQ article answers, even if they mention account topics
(e.g. "how do I reset my password", "how do I cancel a reservation", "what is your refund policy", "app keeps crashing").

Ticket channel: {channel}
Customer-stated urgency flag: {urgency_flag}
Conversation so far:
{history}

Latest message: {message}"""


class ClassifierAgent:
    name = "classifier_agent"

    def __init__(self):
        self.llm = get_llm().with_structured_output(TicketClassification)

    def run(self, message: str, history: str, channel: str, urgency_flag: str) -> TicketClassification:
        return self.llm.invoke(PROMPT.format(message=message, history=history or "(none)", channel=channel,
                                             urgency_flag=urgency_flag or "none"))
