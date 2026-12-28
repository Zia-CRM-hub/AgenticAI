"""CultPass (external customer) database: users, subscriptions, experiences, reservations, payments.
DATA IS SYNTHETIC. Dates are relative to the fixed REFERENCE_NOW so demos are reproducible."""
import json
from datetime import datetime
from pathlib import Path

from sqlalchemy import Boolean, Column, DateTime, Float, ForeignKey, Integer, String, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()
ROOT = Path(__file__).resolve().parents[2]
EXTERNAL_DIR = ROOT / "data" / "external"
CULTPASS_DB = EXTERNAL_DIR / "cultpass.db"
REFERENCE_NOW = datetime(2025, 8, 1, 12, 0)     # "now" for the whole system (reproducible demo)


class CultPassUser(Base):
    __tablename__ = "users"
    id = Column(String, primary_key=True)
    full_name = Column(String)
    email = Column(String, unique=True)
    is_blocked = Column(Boolean, default=False)


class Subscription(Base):
    __tablename__ = "subscriptions"
    id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"))
    tier = Column(String)                    # basic | premium
    status = Column(String)                  # active | paused | cancelled
    monthly_credits = Column(Integer)
    credits_remaining = Column(Integer)
    renewal_date = Column(String)


class Experience(Base):
    __tablename__ = "experiences"
    id = Column(String, primary_key=True)
    title = Column(String)
    description = Column(String)
    location = Column(String)
    starts_at = Column(String)               # 'YYYY-MM-DD HH:MM'
    credits = Column(Integer)
    slots_available = Column(Integer)


class Reservation(Base):
    __tablename__ = "reservations"
    id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"))
    experience_id = Column(String, ForeignKey("experiences.id"))
    status = Column(String)                  # confirmed | cancelled | attended
    credits_spent = Column(Integer)
    created_at = Column(String)


class Payment(Base):
    __tablename__ = "payments"
    id = Column(String, primary_key=True)
    user_id = Column(String, ForeignKey("users.id"))
    amount = Column(Float)
    paid_on = Column(String)
    status = Column(String)                  # paid | failed | refunded
    description = Column(String)


def get_session_factory(path: Path = CULTPASS_DB):
    path.parent.mkdir(parents=True, exist_ok=True)
    return sessionmaker(bind=create_engine(f"sqlite:///{path}"))


def _jsonl(name):
    return [json.loads(l) for l in (EXTERNAL_DIR / name).read_text(encoding="utf-8").splitlines() if l.strip()]


def setup_external_db(path: Path = CULTPASS_DB) -> dict:
    """(Re)create and seed the CultPass database from data/external/*.jsonl plus seeded subscriptions/reservations/payments."""
    if path.exists():
        path.unlink()
    engine = create_engine(f"sqlite:///{path}")
    Base.metadata.create_all(engine)
    S = sessionmaker(bind=engine)
    subs = [("u001", "premium", "active", 8, 6, "2025-08-20"), ("u002", "basic", "active", 4, 1, "2025-08-28"),
            ("u003", "premium", "paused", 8, 8, "2025-09-15"), ("u004", "basic", "cancelled", 4, 0, "2025-07-10"),
            ("u005", "basic", "active", 4, 4, "2025-08-18"), ("u006", "premium", "active", 8, 0, "2025-08-25"),
            ("u007", "basic", "active", 4, 4, "2025-08-30"), ("u008", "basic", "active", 4, 3, "2025-08-31")]
    res = [("r001", "u001", "e001", "confirmed", 2, "2025-07-25"), ("r002", "u001", "e006", "confirmed", 1, "2025-07-26"),
           ("r003", "u002", "e003", "confirmed", 2, "2025-07-29"), ("r004", "u006", "e002", "confirmed", 3, "2025-07-22"),
           ("r005", "u007", "e005", "confirmed", 1, "2025-07-28"), ("r006", "u008", "e006", "confirmed", 1, "2025-07-30"),
           ("r007", "u002", "e009", "confirmed", 1, "2025-07-30"), ("r008", "u001", "e010", "attended", 3, "2025-07-01")]
    pays = [("p001", "u001", 34.0, "2025-07-20", "paid", "Premium plan"), ("p002", "u002", 19.0, "2025-07-28", "paid", "Basic plan"),
            ("p003", "u006", 34.0, "2025-07-25", "paid", "Premium plan"), ("p004", "u007", 19.0, "2025-07-30", "paid", "Basic plan"),
            ("p005", "u008", 19.0, "2025-07-31", "paid", "Basic plan"), ("p006", "u008", 19.0, "2025-07-31", "paid", "Basic plan (duplicate)"),
            ("p007", "u003", 34.0, "2025-07-28", "failed", "Premium plan")]
    with S() as s:
        s.add_all([CultPassUser(**u) for u in _jsonl("cultpass_users.jsonl")])
        s.add_all([Experience(**e) for e in _jsonl("cultpass_experiences.jsonl")])
        s.add_all([Subscription(id=f"s{i+1:03d}", user_id=a, tier=b, status=c, monthly_credits=d, credits_remaining=e, renewal_date=f)
                   for i, (a, b, c, d, e, f) in enumerate(subs)])
        s.add_all([Reservation(id=a, user_id=b, experience_id=c, status=d, credits_spent=e, created_at=f) for a, b, c, d, e, f in res])
        s.add_all([Payment(id=a, user_id=b, amount=c, paid_on=d, status=e, description=f) for a, b, c, d, e, f in pays])
        s.commit()
        counts = {t.name: s.execute(t.select()).fetchall().__len__() for t in Base.metadata.sorted_tables}
    return counts
