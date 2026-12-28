"""UDA-Hub core database: Account, User, Ticket, TicketMetadata, TicketMessage, Knowledge."""
import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import Column, DateTime, Float, ForeignKey, Integer, String, Text, create_engine
from sqlalchemy.orm import declarative_base, relationship, sessionmaker

Base = declarative_base()
ROOT = Path(__file__).resolve().parents[2]
CORE_DIR = ROOT / "data" / "core"
UDAHUB_DB = CORE_DIR / "udahub.db"


class Account(Base):
    __tablename__ = "accounts"
    id = Column(String, primary_key=True)          # one account per customer company (e.g. 'cultpass')
    name = Column(String)


class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True)
    account_id = Column(String, ForeignKey("accounts.id"))
    external_user_id = Column(String, index=True)   # id in the customer's own system (CultPass)
    name = Column(String)
    email = Column(String)


class Ticket(Base):
    __tablename__ = "tickets"
    id = Column(Integer, primary_key=True)
    account_id = Column(String, ForeignKey("accounts.id"))
    user_id = Column(Integer, ForeignKey("users.id"), index=True)
    thread_id = Column(String, index=True)
    channel = Column(String)                        # chat | email | social
    status = Column(String, default="open")        # open | resolved | escalated
    created_at = Column(DateTime, default=datetime.now)
    closed_at = Column(DateTime, nullable=True)
    metadata_ = relationship("TicketMetadata", uselist=False, back_populates="ticket")
    messages = relationship("TicketMessage", back_populates="ticket", order_by="TicketMessage.id")


class TicketMetadata(Base):
    __tablename__ = "ticket_metadata"
    id = Column(Integer, primary_key=True)
    ticket_id = Column(Integer, ForeignKey("tickets.id"), unique=True)
    category = Column(String)
    urgency = Column(String)
    sentiment = Column(String)
    complexity = Column(String)
    priority_score = Column(Float)
    route = Column(String)                          # knowledge_agent | account_agent | escalation_agent
    resolution_type = Column(String)                # kb_answer | account_action | escalated
    confidence = Column(Float)
    assigned_team = Column(String, nullable=True)
    summary = Column(Text, nullable=True)           # escalation summary or resolution summary
    extra = Column(Text, default="{}")              # JSON
    ticket = relationship("Ticket", back_populates="metadata_")


class TicketMessage(Base):
    __tablename__ = "ticket_messages"
    id = Column(Integer, primary_key=True)
    ticket_id = Column(Integer, ForeignKey("tickets.id"), index=True)
    role = Column(String)                           # customer | agent | system
    agent = Column(String, nullable=True)           # which agent produced it
    content = Column(Text)
    created_at = Column(DateTime, default=datetime.now)
    ticket = relationship("Ticket", back_populates="messages")


class Knowledge(Base):
    __tablename__ = "knowledge"
    id = Column(String, primary_key=True)
    account_id = Column(String, ForeignKey("accounts.id"))
    title = Column(String)
    content = Column(Text)
    tags = Column(String)
    embedding = Column(Text, nullable=True)         # JSON list of floats (text-embedding-3-small)


def get_session_factory(path: Path = UDAHUB_DB):
    path.parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False)
