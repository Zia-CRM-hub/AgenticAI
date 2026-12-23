"""Helper library for the AgentsVille Trip Planner (re-created from the project spec).

Contains Pydantic models, mock weather / activity APIs for the fictional city of
AgentsVille, and small utilities. All data is deterministic so evals are reproducible.
"""
from __future__ import annotations

import datetime as dt
import json
import random
import textwrap
from typing import Any, Callable, Dict, List, Optional

from pydantic import BaseModel, Field

CITY = "AgentsVille"

# --------------------------------------------------------------------------- models


class Traveler(BaseModel):
    name: str
    age: int
    interests: List[str]


class Activity(BaseModel):
    activity_id: str
    name: str
    description: str
    location: str = CITY
    date: str  # YYYY-MM-DD
    start_time: str  # HH:MM (24h)
    end_time: str
    price: float  # per person, USD
    related_interests: List[str] = Field(default_factory=list)
    indoor: bool = False


class ActivityRef(BaseModel):
    """An activity placed in an itinerary (mirrors an Activity from the API)."""

    activity_id: str
    name: str
    description: str
    location: str = CITY
    date: str
    start_time: str
    end_time: str
    price: float
    related_interests: List[str] = Field(default_factory=list)


class DayPlan(BaseModel):
    date: str
    weather_summary: str
    activities: List[ActivityRef]
    day_cost: float = 0.0
    reasoning: str = ""


class TravelPlan(BaseModel):
    city: str
    start_date: str
    end_date: str
    total_cost: float
    days: List[DayPlan]
    overall_reasoning: str = ""


class ToolCall(BaseModel):
    tool_name: str
    arguments: Dict[str, Any] = Field(default_factory=dict)


# ----------------------------------------------------------------- mock data (seeded)

_WEATHER_CYCLE = [
    ("sunny", 26, 0.0), ("partly cloudy", 23, 0.1), ("rainy", 17, 0.8),
    ("sunny", 27, 0.0), ("stormy", 15, 0.9), ("cloudy", 20, 0.2), ("sunny", 25, 0.0),
]

_ACTIVITY_CATALOG = [
    # (name, description, interests, indoor, price, slot)
    ("Open-Air Jazz Picnic", "Live jazz in Central Park with a catered picnic on the lawn.", ["music", "food"], False, 45, "10:00-12:30"),
    ("Neural Net Art Gallery", "Indoor gallery of AI-generated and generative art installations.", ["art", "technology"], True, 25, "10:00-12:00"),
    ("Street Food Crawl", "Guided evening tasting of AgentsVille's best street stalls (covered market).", ["food", "culture"], True, 55, "18:00-20:30"),
    ("Riverside Kayak Tour", "Paddle the AgentsVille river past the old town. Outdoor activity.", ["adventure", "nature"], False, 60, "09:00-11:30"),
    ("Tech Meetup: Agents Unplugged", "Evening talk and networking for AI builders at the Innovation Hub.", ["technology", "networking"], True, 15, "18:30-21:00"),
    ("Old Town Walking Tour", "Two-hour guided walk through the historic quarter. Outdoor.", ["history", "culture"], False, 20, "14:00-16:00"),
    ("Museum of Prompt History", "Interactive indoor museum on the history of computing and language.", ["history", "technology"], True, 30, "13:00-15:30"),
    ("Botanical Garden Stroll", "Relaxed outdoor stroll through glasshouses and gardens.", ["nature", "relaxation"], False, 12, "11:00-13:00"),
    ("Cooking Class: Local Flavors", "Hands-on indoor class cooking regional dishes.", ["food", "culture"], True, 70, "16:00-19:00"),
    ("Sunset Rooftop Concert", "Open-air rooftop concert with skyline views.", ["music", "culture"], False, 40, "19:00-21:30"),
]


def _rng(date: str) -> random.Random:
    return random.Random(date)


def get_weather_forecast(date: str) -> dict:
    """Mock weather API for one date (YYYY-MM-DD)."""
    d = dt.date.fromisoformat(date)
    cond, temp, rain = _WEATHER_CYCLE[(d.toordinal() * 3) % len(_WEATHER_CYCLE)]
    return {"date": date, "condition": cond, "temperature_c": temp, "precipitation_chance": rain}


def get_activities(date: str) -> List[dict]:
    """Mock activities API for one date: a deterministic subset of the catalog."""
    r = _rng(date)
    chosen = r.sample(range(len(_ACTIVITY_CATALOG)), k=5)
    out = []
    for i in sorted(chosen):
        name, desc, interests, indoor, price, slot = _ACTIVITY_CATALOG[i]
        start, end = slot.split("-")
        out.append(Activity(
            activity_id=f"{date}-{i:02d}", name=name, description=desc, date=date,
            start_time=start, end_time=end, price=float(price),
            related_interests=interests, indoor=indoor,
        ).model_dump())
    return out


def get_weather_for_dates(start: str, end: str) -> Dict[str, dict]:
    return {d: get_weather_forecast(d) for d in date_range(start, end)}


def get_activities_for_dates(start: str, end: str) -> Dict[str, List[dict]]:
    return {d: get_activities(d) for d in date_range(start, end)}


# ------------------------------------------------------------------------ utilities


def date_range(start: str, end: str) -> List[str]:
    s, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    return [(s + dt.timedelta(days=i)).isoformat() for i in range((e - s).days + 1)]


def print_in_box(text: str, width: int = 100) -> None:
    lines: List[str] = []
    for para in str(text).splitlines() or [""]:
        lines.extend(textwrap.wrap(para, width) or [""])
    print("┌" + "─" * (width + 2) + "┐")
    for ln in lines:
        print(f"│ {ln:<{width}} │")
    print("└" + "─" * (width + 2) + "┘")


def tool_schema(fn: Callable) -> str:
    """Render a tool's name + docstring for inclusion in a prompt."""
    return f"- {fn.__name__}\n{textwrap.indent(textwrap.dedent(fn.__doc__ or '').strip(), '    ')}"
