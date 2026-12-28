"""UDA-Hub workflow: a Supervisor-pattern multi-agent LangGraph built from scratch (no prebuilt agents/graphs).

START -> intake -> classify -> supervise --+--> knowledge_agent --(confident?)--> finalize
                                           +--> account_agent ---(needs human?)--> finalize
                                           +--> escalation_agent ----------------> finalize
finalize -> memory_update -> END       (knowledge/account nodes can divert to escalation_agent)
"""
import operator
import uuid
from datetime import datetime
from typing import Annotated, Any, Dict, List, Optional

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from typing_extensions import TypedDict

from agentic import ticket_store as store
from agentic.agents.account_agent import AccountAgent
from agentic.agents.classifier import ClassifierAgent
from agentic.agents.escalation_agent import EscalationAgent
from agentic.agents.knowledge_agent import KnowledgeAgent
from agentic.agents.memory_agent import MemoryAgent
from agentic.agents.supervisor import SupervisorAgent
from agentic.logger import log_event
from agentic.tools.account_tools import get_customer_profile
from data.models.cultpass import REFERENCE_NOW

FALLBACK_REPLY = ("I'm sorry, something went wrong on our side while handling your request. "
                  "I've passed it to our support team, who will follow up with you.")


class TicketState(TypedDict, total=False):
    messages: Annotated[List[BaseMessage], add_messages]   # short-term memory: whole conversation of the thread
    user_message: str
    user_id: str
    channel: str
    urgency_flag: Optional[str]
    thread_id: str
    ticket_id: int
    status: str                       # open | resolved | escalated   (persists across turns of a thread)
    profile: Dict[str, Any]
    memories: List[str]               # long-term memories recalled for this turn
    past_tickets: List[Dict]
    classification: Dict[str, Any]
    priority_score: float
    route: str
    route_reason: str
    retrieval: Dict[str, Any]
    account: Dict[str, Any]
    needs_escalation: bool
    escalate_reason: str
    attempts: List[str]
    resolution_type: str
    confidence: float
    summary: str
    team: str
    reply: str
    tools_used: List[str]
    trace: Annotated[List[str], operator.add]   # every node that ran, across turns (inspectable per thread)


def _history(messages: List[BaseMessage], skip_last: bool = False) -> str:
    msgs = messages[:-1] if skip_last else messages
    return "\n".join(f"{'Customer' if m.type == 'human' else 'Assistant'}: {m.content}" for m in msgs)


class UDAHub:
    def __init__(self):
        self.classifier, self.supervisor = ClassifierAgent(), SupervisorAgent()
        self.knowledge, self.account = KnowledgeAgent(), AccountAgent()
        self.escalation, self.memory = EscalationAgent(), MemoryAgent()
        self.graph = self._build()

    # ------------------------------------------------------------------ nodes
    def intake(self, s: TicketState) -> Dict:
        tid = s.get("thread_id")
        ticket_id = s.get("ticket_id") or store.create_ticket(s["user_id"], tid, s.get("channel", "chat"))
        status = s.get("status") or "open"
        if status == "resolved":
            status = "open"                                   # customer wrote again: reopen
        store.add_message(ticket_id, "customer", s["user_message"])
        profile = get_customer_profile(s["user_id"])
        memories = self.memory.recall(s["user_id"], s["user_message"]) if profile.get("found") else []
        past = store.history_for_user(s["user_id"], exclude_ticket=ticket_id)
        log_event("intake", ticket_id, tid, agent="intake", user_id=s["user_id"], channel=s.get("channel"),
                  memories_recalled=len(memories), past_tickets=len(past), customer_found=profile.get("found"))
        return {"ticket_id": ticket_id, "status": status, "profile": profile, "memories": memories, "past_tickets": past,
                "needs_escalation": False, "escalate_reason": "", "attempts": [], "tools_used": [], "retrieval": {},
                "account": {}, "trace": ["intake"]}

    def classify(self, s: TicketState) -> Dict:
        try:
            c = self.classifier.run(s["user_message"], _history(s["messages"], skip_last=True),
                                    s.get("channel", "chat"), s.get("urgency_flag")).model_dump()
        except Exception as e:  # noqa: BLE001
            log_event("error", s["ticket_id"], s["thread_id"], agent="classifier_agent", error=str(e))
            c = {"category": "other", "urgency": "medium", "sentiment": "neutral", "complexity": "high",
                 "requires_account_action": False, "confidence": 0.0, "reasoning": f"classifier failed: {e}"}
        log_event("classification", s["ticket_id"], s["thread_id"], agent="classifier_agent", **c)
        return {"classification": c, "trace": ["classify"]}

    def supervise(self, s: TicketState) -> Dict:
        c = s["classification"]
        repeat = store.recent_tickets_same_category(s["user_id"], c["category"], exclude_ticket=s["ticket_id"])
        score = self.supervisor.priority_score(c, s["profile"], s.get("channel", "chat"), repeat, s.get("urgency_flag"))
        route, reason = self.supervisor.route({**s, "priority_score": score})
        store.update_ticket(s["ticket_id"], category=c["category"], urgency=c["urgency"], sentiment=c["sentiment"],
                            complexity=c["complexity"], priority_score=score, route=route)
        log_event("routing", s["ticket_id"], s["thread_id"], agent="supervisor_agent", route=route, reason=reason,
                  priority_score=score, repeat_contacts=repeat, category=c["category"], channel=s.get("channel"))
        return {"priority_score": score, "route": route, "route_reason": reason, "trace": ["supervise"]}

    def knowledge_node(self, s: TicketState) -> Dict:
        prior = [m.content for m in s["messages"][:-1] if m.type == "human"]
        r = self.knowledge.run(s["user_message"], prior, _history(s["messages"], skip_last=True), s["profile"], s["memories"])
        log_event("retrieval", s["ticket_id"], s["thread_id"], agent="knowledge_agent", hits=r["hits"], top_score=r["top_score"],
                  confidence=r["confidence"], decision=r["decision"], why=r["why"], article_ids=r["article_ids"])
        if r["decision"] == "resolve":
            return {"retrieval": r, "reply": r["answer"], "status": "resolved", "resolution_type": "kb_answer",
                    "confidence": r["confidence"], "summary": f"Answered from {', '.join(r['article_ids'])}",
                    "trace": ["knowledge_agent"]}
        return {"retrieval": r, "needs_escalation": True, "escalate_reason": f"No confident knowledge-base answer ({r['why']})",
                "attempts": [f"knowledge search (top score {r['top_score']}, confidence {r['confidence']})"],
                "confidence": r["confidence"], "trace": ["knowledge_agent"]}

    def account_node(self, s: TicketState) -> Dict:
        try:
            out = self.account.run(s["ticket_id"], s["thread_id"], s["user_id"], s["messages"], s["profile"], s["memories"],
                                   REFERENCE_NOW.strftime("%Y-%m-%d %H:%M"))
        except Exception as e:  # noqa: BLE001
            log_event("error", s["ticket_id"], s["thread_id"], agent="account_agent", error=str(e))
            return {"needs_escalation": True, "escalate_reason": f"account agent failed: {e}",
                    "attempts": ["account agent crashed"], "trace": ["account_agent"]}
        r = out["result"]
        log_event("account_result", s["ticket_id"], s["thread_id"], agent="account_agent", tools_used=out["tools_used"], **r)
        base = {"account": r, "tools_used": out["tools_used"], "confidence": r["confidence"], "trace": ["account_agent"]}
        if r["needs_human"]:
            return {**base, "needs_escalation": True, "escalate_reason": r["reason"],
                    "attempts": [f"account tools used: {out['tools_used']}"], "reply": r["reply"]}
        return {**base, "reply": r["reply"], "status": "resolved" if r["resolved"] else "open",
                "resolution_type": "account_action" if r["resolved"] else "awaiting_customer",
                "summary": r["reason"]}

    def escalation_node(self, s: TicketState) -> Dict:
        if s.get("status") == "escalated":      # follow-up message on an already escalated ticket
            reply = (f"Thanks for the update. Your ticket #{s['ticket_id']} is already with our support team and I've "
                     "added your message to it. A specialist will follow up with you.")
            log_event("escalation_followup", s["ticket_id"], s["thread_id"], agent="escalation_agent")
            return {"reply": reply, "resolution_type": "escalated", "trace": ["escalation_agent"]}
        reason = s.get("escalate_reason") or s.get("route_reason", "")
        es = self.escalation.run(name=s["profile"].get("name", "unknown customer"), tier=s["profile"].get("tier"),
                                 channel=s.get("channel"), score=s["priority_score"], classification=s["classification"],
                                 reason=reason, attempts="; ".join(s.get("attempts", [])) or "none", memories="; ".join(s["memories"]) or "none",
                                 past=s["past_tickets"] or "none", history=_history(s["messages"]))
        log_event("escalation", s["ticket_id"], s["thread_id"], agent="escalation_agent", priority=es.priority, team=es.team,
                  reason=reason, summary=es.summary, next_steps=es.suggested_next_steps)
        return {"reply": es.customer_message, "status": "escalated", "resolution_type": "escalated", "team": es.team,
                "summary": f"[{es.priority}] {es.summary} | Next: {'; '.join(es.suggested_next_steps)}",
                "trace": ["escalation_agent"]}

    def finalize(self, s: TicketState) -> Dict:
        reply = s["reply"]
        store.add_message(s["ticket_id"], "agent", reply, agent=s["trace"][-1])
        store.update_ticket(s["ticket_id"], status=s["status"], resolution_type=s.get("resolution_type"),
                            confidence=s.get("confidence"), summary=s.get("summary"), assigned_team=s.get("team"))
        log_event("outcome", s["ticket_id"], s["thread_id"], agent="finalize", status=s["status"],
                  resolution_type=s.get("resolution_type"), confidence=s.get("confidence"), route=s.get("route"))
        return {"messages": [AIMessage(content=reply)], "trace": ["finalize"]}

    def memory_update(self, s: TicketState) -> Dict:
        if s["profile"].get("found") and not s["profile"].get("is_blocked"):
            # only the latest exchange (+ outcome) is sent to the memory manager: prior turns were already processed
            last = s["messages"][-2:] if len(s["messages"]) >= 2 else s["messages"]
            transcript = [{"role": "user" if m.type == "human" else "assistant", "content": m.content} for m in last]
            transcript.append({"role": "user", "content": f"(ticket outcome: {s['status']}; {s.get('summary', '')})"})
            self.memory.update(s["user_id"], transcript, s["ticket_id"], s["thread_id"])
        return {"trace": ["memory_update"]}

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(TicketState)
        for name, fn in [("intake", self.intake), ("classify", self.classify), ("supervise", self.supervise),
                         ("knowledge_agent", self.knowledge_node), ("account_agent", self.account_node),
                         ("escalation_agent", self.escalation_node), ("finalize", self.finalize),
                         ("memory_update", self.memory_update)]:
            g.add_node(name, fn)
        g.add_edge(START, "intake")
        g.add_edge("intake", "classify")
        g.add_edge("classify", "supervise")
        g.add_conditional_edges("supervise", lambda s: s["route"],
                                {"knowledge_agent": "knowledge_agent", "account_agent": "account_agent",
                                 "escalation_agent": "escalation_agent"})
        after = lambda s: "escalation_agent" if s.get("needs_escalation") else "finalize"   # noqa: E731
        g.add_conditional_edges("knowledge_agent", after, {"escalation_agent": "escalation_agent", "finalize": "finalize"})
        g.add_conditional_edges("account_agent", after, {"escalation_agent": "escalation_agent", "finalize": "finalize"})
        g.add_edge("escalation_agent", "finalize")
        g.add_edge("finalize", "memory_update")
        g.add_edge("memory_update", END)
        return g.compile(checkpointer=InMemorySaver())

    # ------------------------------------------------------------------ public API
    def handle(self, user_id: str, message: str, thread_id: Optional[str] = None, channel: str = "chat",
               urgency_flag: Optional[str] = None) -> Dict[str, Any]:
        """Process one customer message. Reuse thread_id to continue the same ticket/conversation."""
        thread_id = thread_id or f"thread-{uuid.uuid4().hex[:8]}"
        cfg = {"configurable": {"thread_id": thread_id}, "recursion_limit": 30}
        try:
            out = self.graph.invoke({"messages": [HumanMessage(content=message)], "user_message": message, "user_id": user_id,
                                     "channel": channel, "urgency_flag": urgency_flag, "thread_id": thread_id}, cfg)
        except Exception as e:  # noqa: BLE001  - never leave a customer without an answer
            snap = self.graph.get_state(cfg).values
            tid = snap.get("ticket_id")
            log_event("fatal_error", tid, thread_id, agent="workflow", error=f"{type(e).__name__}: {e}")
            if tid:
                store.add_message(tid, "agent", FALLBACK_REPLY, agent="fallback")
                store.update_ticket(tid, status="escalated", resolution_type="system_error")
            return {"reply": FALLBACK_REPLY, "thread_id": thread_id, "ticket_id": tid, "status": "escalated", "route": None,
                    "error": str(e)}
        return {"reply": out["reply"], "thread_id": thread_id, "ticket_id": out["ticket_id"], "status": out["status"],
                "route": out["route"], "route_reason": out["route_reason"], "classification": out["classification"],
                "priority_score": out["priority_score"], "confidence": out.get("confidence"),
                "tools_used": out.get("tools_used", []), "retrieval": out.get("retrieval"), "memories_used": out["memories"]}

    def inspect(self, thread_id: str) -> Dict[str, Any]:
        """Inspect the workflow state of a thread (messages, route, tool usage, trace)."""
        v = self.graph.get_state({"configurable": {"thread_id": thread_id}}).values
        return {"ticket_id": v.get("ticket_id"), "status": v.get("status"), "route": v.get("route"),
                "tools_used": v.get("tools_used"), "trace": v.get("trace"),
                "messages": [(m.type, m.content) for m in v.get("messages", [])]}
