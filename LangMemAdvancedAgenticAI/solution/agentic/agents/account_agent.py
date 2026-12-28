"""Account-operations agent: hand-written tool-calling loop (no prebuilt agent) over the CultPass DB tools."""
from typing import Dict, List

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from agentic.config import MAX_TOOL_ROUNDS, get_llm
from agentic.logger import log_event
from agentic.schemas import AccountResult
from agentic.tools.account_tools import make_account_tools
from agentic.tools.kb_tools import search_knowledge_base

SYSTEM = """You are the Account Operations agent of CultPass support. You act ONLY on the authenticated customer's own
account, using your tools. Rules:
- Look up facts with tools before answering; never guess balances, dates or statuses.
- For policies (refund rules, cancellation rules) call search_knowledge_base and follow the article.
- Perform an action only when the customer clearly asked for it. If a request is ambiguous (e.g. several reservations
  match), ask which one in your reply and set resolved=false, needs_human=false.
- Refunds: when the customer asks for a refund, identify the payment with list_payments and ALWAYS call
  request_billing_refund. The tool is the only authority on eligibility (amount, age, credits used since the charge,
  duplicates). Never decide yourself that a refund is or is not allowed, and never tell the customer it is refused unless
  the tool returned approved=false.
- If a tool says needs_human=true, or something fails repeatedly, set needs_human=true and tell the customer a specialist
  will review it. Never promise a refund that a tool did not approve.
- Never ask for or reveal card numbers or passwords.
Customer: {name} (plan {tier}, subscription {sub}, {credits} credits). Today is {today}.
Remembered about this customer: {memories}"""

REFUND_NUDGE = ("The customer asked for a refund but you have not called request_billing_refund. Call it now for the "
                "right payment (use list_payments if needed) and base your answer only on its result.")

FINAL = "Now produce your final structured result for this ticket."


class AccountAgent:
    name = "account_agent"

    def __init__(self):
        self.llm = get_llm()

    def run(self, ticket_id, thread_id, user_id: str, messages: List, profile: Dict, memories: List[str], today: str) -> Dict:
        tools = make_account_tools(user_id, ticket_id, thread_id) + [search_knowledge_base]
        tmap = {t.name: t for t in tools}
        bound = self.llm.bind_tools(tools)
        msgs = [SystemMessage(content=SYSTEM.format(name=profile.get("name"), tier=profile.get("tier"),
                sub=profile.get("subscription_status"), credits=profile.get("credits_remaining"),
                today=today, memories="; ".join(memories) or "nothing yet"))] + list(messages)
        used: List[str] = []
        wants_refund = any("refund" in str(getattr(m, "content", "")).lower()
                           for m in messages if isinstance(m, HumanMessage))
        nudged = False
        for _ in range(MAX_TOOL_ROUNDS):
            ai = bound.invoke(msgs)
            msgs.append(ai)
            if not ai.tool_calls:
                # Guard: eligibility is decided by the tool, never by the model's own reading of the policy.
                if wants_refund and "request_billing_refund" not in used and not nudged:
                    nudged = True
                    msgs.append(HumanMessage(content=REFUND_NUDGE))
                    continue
                break
            for c in ai.tool_calls:
                used.append(c["name"])
                try:
                    out = tmap[c["name"]].invoke(c["args"])
                except Exception as e:  # noqa: BLE001
                    out = {"error": f"tool failed: {e}"}
                    log_event("tool_error", ticket_id, thread_id, agent=self.name, tool=c["name"], error=str(e))
                msgs.append(ToolMessage(content=str(out), tool_call_id=c["id"]))
        msgs.append(HumanMessage(content=FINAL))
        res = self.llm.with_structured_output(AccountResult).invoke(msgs)
        return {"result": res.model_dump(), "tools_used": used}
