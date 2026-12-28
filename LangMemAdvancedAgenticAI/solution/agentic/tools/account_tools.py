"""Support-operation tools that abstract the CultPass database.

Tools are created per ticket with the *authenticated* customer's id bound in (make_account_tools), so the LLM
can never read or modify another customer's data: it supplies only record ids (reservation/payment), which are
validated to belong to the bound customer. Every tool returns a structured dict and never raises.
"""
from datetime import datetime
from typing import Dict, List

from langchain_core.tools import tool

from agentic.logger import log_event
from data.models.cultpass import (REFERENCE_NOW, CultPassUser, Experience, Payment, Reservation,
                                  Subscription, get_session_factory)

AUTO_REFUND_LIMIT_USD = 20.0
REFUND_WINDOW_DAYS = 14
CANCEL_CREDIT_RETURN_HOURS = 24


def make_account_tools(user_id: str, ticket_id=None, thread_id=None) -> List:
    S = get_session_factory()

    def _log(name, args, result):
        log_event("tool_call", ticket_id, thread_id, agent="account_agent", tool=name, args=args,
                  ok="error" not in result)
        return result

    @tool
    def get_account_info() -> dict:
        """Look up the customer's CultPass account: name, email and whether the account is blocked."""
        with S() as s:
            u = s.get(CultPassUser, user_id)
            if not u:
                return _log("get_account_info", {}, {"error": "account not found"})
            return _log("get_account_info", {}, {"user_id": u.id, "name": u.full_name, "email": u.email,
                                                 "is_blocked": u.is_blocked})

    @tool
    def get_subscription() -> dict:
        """Get the customer's subscription: tier, status (active/paused/cancelled), credits remaining, renewal date."""
        with S() as s:
            sub = s.query(Subscription).filter_by(user_id=user_id).first()
            if not sub:
                return _log("get_subscription", {}, {"error": "no subscription found"})
            return _log("get_subscription", {}, {"tier": sub.tier, "status": sub.status,
                                                 "monthly_credits": sub.monthly_credits,
                                                 "credits_remaining": sub.credits_remaining,
                                                 "renewal_date": sub.renewal_date})

    @tool
    def list_reservations() -> dict:
        """List the customer's reservations with experience title, start time, credits and status."""
        with S() as s:
            rows = (s.query(Reservation, Experience).join(Experience, Experience.id == Reservation.experience_id)
                    .filter(Reservation.user_id == user_id).all())
            return _log("list_reservations", {}, {"reservations": [
                {"reservation_id": r.id, "experience": e.title, "starts_at": e.starts_at,
                 "credits_spent": r.credits_spent, "status": r.status} for r, e in rows]})

    @tool
    def cancel_reservation(reservation_id: str) -> dict:
        """Cancel one of the customer's confirmed reservations. Credits are returned only if the experience
        starts more than 24 hours from now; otherwise the reservation is cancelled without credit return."""
        args = {"reservation_id": reservation_id}
        with S() as s:
            r = s.get(Reservation, reservation_id)
            if not r or r.user_id != user_id:
                return _log("cancel_reservation", args, {"error": "reservation not found for this customer"})
            if r.status != "confirmed":
                return _log("cancel_reservation", args, {"error": f"reservation is '{r.status}', only confirmed ones can be cancelled"})
            exp = s.get(Experience, r.experience_id)
            hours = (datetime.strptime(exp.starts_at, "%Y-%m-%d %H:%M") - REFERENCE_NOW).total_seconds() / 3600
            r.status = "cancelled"
            returned = 0
            if hours > CANCEL_CREDIT_RETURN_HOURS:
                sub = s.query(Subscription).filter_by(user_id=user_id).first()
                if sub:
                    sub.credits_remaining += r.credits_spent
                    returned = r.credits_spent
            s.commit()
            return _log("cancel_reservation", args, {"cancelled": True, "reservation_id": reservation_id,
                        "experience": exp.title, "hours_before_start": round(hours, 1), "credits_returned": returned,
                        "note": "credits returned" if returned else "less than 24h before start: no credit return"})

    @tool
    def update_subscription_status(action: str) -> dict:
        """Change the subscription status. action must be 'pause', 'resume' or 'cancel'."""
        args = {"action": action}
        target = {"pause": "paused", "resume": "active", "cancel": "cancelled"}.get(action.strip().lower())
        if not target:
            return _log("update_subscription_status", args, {"error": "action must be pause, resume or cancel"})
        with S() as s:
            sub = s.query(Subscription).filter_by(user_id=user_id).first()
            if not sub:
                return _log("update_subscription_status", args, {"error": "no subscription found"})
            if sub.status == target:
                return _log("update_subscription_status", args, {"error": f"subscription is already {target}"})
            if sub.status == "cancelled" and target != "cancelled":
                return _log("update_subscription_status", args, {"error": "cancelled subscriptions must be re-purchased in the app"})
            old, sub.status = sub.status, target
            s.commit()
            return _log("update_subscription_status", args, {"previous_status": old, "new_status": target})

    @tool
    def list_payments() -> dict:
        """List the customer's payments (id, amount, date, status, description)."""
        with S() as s:
            rows = s.query(Payment).filter_by(user_id=user_id).all()
            return _log("list_payments", {}, {"payments": [
                {"payment_id": p.id, "amount": p.amount, "paid_on": p.paid_on, "status": p.status,
                 "description": p.description} for p in rows]})

    @tool
    def request_billing_refund(payment_id: str, reason: str) -> dict:
        """Request a refund for a payment. Auto-approved only for paid subscription charges <= $20, within 14 days,
        with no reservations made since. Anything else returns approved=False with a reason (and needs_human=True
        when a human billing review is required, e.g. amounts above $20 or suspected duplicate charges)."""
        args = {"payment_id": payment_id, "reason": reason}
        with S() as s:
            p = s.get(Payment, payment_id)
            if not p or p.user_id != user_id:
                return _log("request_billing_refund", args, {"error": "payment not found for this customer"})
            if p.status != "paid":
                return _log("request_billing_refund", args, {"approved": False, "needs_human": False,
                            "reason": f"payment status is '{p.status}', nothing to refund"})
            dupes = s.query(Payment).filter(Payment.user_id == user_id, Payment.paid_on == p.paid_on,
                                            Payment.amount == p.amount, Payment.status == "paid").count()
            if dupes > 1:
                return _log("request_billing_refund", args, {"approved": False, "needs_human": True,
                            "reason": "possible duplicate charge - requires billing team verification"})
            age = (REFERENCE_NOW - datetime.strptime(p.paid_on, "%Y-%m-%d")).days
            if p.amount > AUTO_REFUND_LIMIT_USD:
                return _log("request_billing_refund", args, {"approved": False, "needs_human": True,
                            "reason": f"amount ${p.amount:.2f} exceeds the ${AUTO_REFUND_LIMIT_USD:.0f} auto-refund limit"})
            if age > REFUND_WINDOW_DAYS:
                return _log("request_billing_refund", args, {"approved": False, "needs_human": False,
                            "reason": f"charge is {age} days old; refunds are limited to {REFUND_WINDOW_DAYS} days"})
            used = s.query(Reservation).filter(Reservation.user_id == user_id, Reservation.created_at >= p.paid_on,
                                               Reservation.status.in_(["confirmed", "attended"])).count()
            if used:
                return _log("request_billing_refund", args, {"approved": False, "needs_human": False,
                            "reason": "credits from this billing period were used, so the charge is not refundable"})
            p.status = "refunded"
            s.commit()
            return _log("request_billing_refund", args, {"approved": True, "refunded_amount": p.amount,
                        "eta": "5-10 business days to the original payment method"})

    return [get_account_info, get_subscription, list_reservations, cancel_reservation,
            update_subscription_status, list_payments, request_billing_refund]


def get_customer_profile(user_id: str) -> Dict:
    """Read-only helper for the workflow (not an LLM tool): name, tier, status, blocked flag."""
    S = get_session_factory()
    with S() as s:
        u = s.get(CultPassUser, user_id)
        if not u:
            return {"found": False}
        sub = s.query(Subscription).filter_by(user_id=user_id).first()
        return {"found": True, "name": u.full_name, "email": u.email, "is_blocked": bool(u.is_blocked),
                "tier": sub.tier if sub else None, "subscription_status": sub.status if sub else None,
                "credits_remaining": sub.credits_remaining if sub else None}
