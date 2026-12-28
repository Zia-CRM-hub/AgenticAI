"""Persistence of tickets and conversation history in the UDA-Hub core database."""
import json
from datetime import datetime
from typing import Dict, List, Optional

from data.models.udahub import Account, Ticket, TicketMessage, TicketMetadata, User, get_session_factory

ACCOUNT_ID = "cultpass"
S = get_session_factory()


def ensure_user(external_user_id: str, name: str = None, email: str = None) -> int:
    with S() as s:
        if not s.get(Account, ACCOUNT_ID):
            s.add(Account(id=ACCOUNT_ID, name="CultPass"))
        u = s.query(User).filter_by(account_id=ACCOUNT_ID, external_user_id=external_user_id).first()
        if not u:
            u = User(account_id=ACCOUNT_ID, external_user_id=external_user_id, name=name, email=email)
            s.add(u)
        s.commit()
        return u.id


def create_ticket(external_user_id: str, thread_id: str, channel: str) -> int:
    uid = ensure_user(external_user_id)
    with S() as s:
        t = Ticket(account_id=ACCOUNT_ID, user_id=uid, thread_id=thread_id, channel=channel, status="open")
        s.add(t)
        s.flush()
        s.add(TicketMetadata(ticket_id=t.id))
        s.commit()
        return t.id


def add_message(ticket_id: int, role: str, content: str, agent: str = None):
    with S() as s:
        s.add(TicketMessage(ticket_id=ticket_id, role=role, agent=agent, content=content))
        s.commit()


def update_ticket(ticket_id: int, status: str = None, **meta):
    with S() as s:
        t = s.get(Ticket, ticket_id)
        if status:
            t.status = status
            t.closed_at = datetime.now() if status == "resolved" else None
        m = s.query(TicketMetadata).filter_by(ticket_id=ticket_id).first()
        for k, v in meta.items():
            if hasattr(m, k):
                setattr(m, k, v)
            else:
                extra = json.loads(m.extra or "{}")
                extra[k] = v
                m.extra = json.dumps(extra, default=str)
        s.commit()


def get_ticket(ticket_id: int) -> Dict:
    with S() as s:
        t = s.get(Ticket, ticket_id)
        m = t.metadata_
        return {"id": t.id, "status": t.status, "channel": t.channel, "thread_id": t.thread_id,
                "category": m.category, "urgency": m.urgency, "sentiment": m.sentiment, "priority_score": m.priority_score,
                "route": m.route, "resolution_type": m.resolution_type, "confidence": m.confidence,
                "assigned_team": m.assigned_team, "summary": m.summary,
                "messages": [{"role": x.role, "agent": x.agent, "content": x.content} for x in t.messages]}


def history_for_user(external_user_id: str, exclude_ticket: int = None, limit: int = 3) -> List[Dict]:
    """Previous tickets of a returning customer (most recent first) with outcome and summary."""
    with S() as s:
        u = s.query(User).filter_by(account_id=ACCOUNT_ID, external_user_id=external_user_id).first()
        if not u:
            return []
        q = s.query(Ticket).filter(Ticket.user_id == u.id)
        if exclude_ticket:
            q = q.filter(Ticket.id != exclude_ticket)
        out = []
        for t in q.order_by(Ticket.id.desc()).limit(limit).all():
            first = next((m.content for m in t.messages if m.role == "customer"), "")
            out.append({"ticket_id": t.id, "status": t.status, "category": t.metadata_.category if t.metadata_ else None,
                        "created_at": t.created_at.isoformat(timespec="minutes"), "first_message": first[:160],
                        "outcome": (t.metadata_.summary or t.metadata_.resolution_type) if t.metadata_ else None})
        return out


def recent_tickets_same_category(external_user_id: str, category: str, exclude_ticket: int = None) -> int:
    return sum(1 for h in history_for_user(external_user_id, exclude_ticket, limit=10) if h["category"] == category)
