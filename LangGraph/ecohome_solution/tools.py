"""Agent tools: weather, pricing, usage/solar database queries, RAG tips and savings calculator."""
import os
import re
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional

import chromadb
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_openai import OpenAIEmbeddings

from models.energy import (GRID_CO2_KG_PER_KWH, TODAY, DatabaseManager, price_per_kwh,
                           solar_kw, weather_for)

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
DOCS_DIR = ROOT / "data" / "documents"
VECTORSTORE_DIR = ROOT / "data" / "vectorstore"
EMBED_MODEL = "text-embedding-3-small"
db_manager = DatabaseManager()


def _parse_date(value: Optional[str]) -> date:
    """Accept YYYY-MM-DD, 'today' or 'tomorrow' (relative to the project's reference date)."""
    v = (value or "today").strip().lower()
    if v == "today":
        return TODAY
    if v == "tomorrow":
        return TODAY + timedelta(days=1)
    return datetime.strptime(v, "%Y-%m-%d").date()


# --------------------------------------------------------------------------- external data (mocked)
@tool
def get_weather_forecast(location: str, days: int = 3) -> dict:
    """Get the daily weather forecast (and expected solar output) for a location.

    Args:
        location: City or address, e.g. "San Francisco, CA".
        days: Number of days to forecast starting tomorrow (1-7).
    Returns a dict with per-day condition, cloud cover, high/low in C, expected solar kWh for a 6 kW array
    and an hourly solar profile for the best hours. Data is mocked deterministically.
    """
    try:
        days = max(1, min(int(days), 7))
        out = []
        for i in range(1, days + 1):
            d = TODAY + timedelta(days=i)
            w = weather_for(d)
            hourly = {h: solar_kw(h, w["solar_factor"]) for h in range(6, 20)}
            w["expected_solar_kwh"] = round(sum(hourly.values()), 1)
            w["best_solar_hours"] = "10:00-15:00" if w["cloud_cover"] < 0.55 else "limited solar all day"
            w["weekday"] = d.strftime("%A")
            out.append(w)
        return {"location": location, "forecast": out}
    except Exception as e:  # noqa: BLE001
        return {"error": f"weather forecast failed: {e}"}


@tool
def get_electricity_prices(date: str = "today") -> dict:
    """Get hourly time-of-use electricity prices ($/kWh) for a date.

    Args:
        date: 'YYYY-MM-DD', 'today' or 'tomorrow'.
    Returns hourly prices, the cheapest and most expensive windows, and rate-band definitions.
    Weekdays have a 4-9 PM peak; weekends have no peak band. Data is mocked.
    """
    try:
        d = _parse_date(date)
        hourly = {f"{h:02d}:00": price_per_kwh(d, h) for h in range(24)}
        return {"date": d.isoformat(), "weekday": d.strftime("%A"), "currency": "USD/kWh",
                "hourly_prices": hourly,
                "bands": {"off_peak": "23:00-07:00 at 0.12",
                          "standard": "07:00-16:00 and 21:00-23:00 at 0.22",
                          "peak": ("16:00-21:00 at 0.38" if d.weekday() < 5 else "none (weekend)")},
                "cheapest_window": "23:00-07:00 (0.12)",
                "most_expensive_window": "16:00-21:00 (0.38)" if d.weekday() < 5 else "07:00-23:00 (0.22)"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"electricity price lookup failed: {e}. Use YYYY-MM-DD."}


# --------------------------------------------------------------------------- internal data (SQLite)
@tool
def query_energy_usage(start_date: str, end_date: str, device_type: Optional[str] = None) -> dict:
    """Query historical household energy usage between two dates (inclusive, YYYY-MM-DD).

    Data exists for 2025-06-01 to 2025-07-31. Optional device_type: ev_charger, hvac, dishwasher,
    washing_machine, pool_pump or water_heater. Returns totals, per-device kWh and cost, the share of
    consumption during the 4-9 PM peak, and the average hourly profile.
    """
    try:
        rows = db_manager.get_usage_by_date_range(start_date, end_date, device_type)
        if not rows:
            return {"message": "No usage data in that range (history covers 2025-06-01 to 2025-07-31).",
                    "start_date": start_date, "end_date": end_date}
        by_dev = defaultdict(lambda: [0.0, 0.0])
        by_hour = defaultdict(float)
        peak = 0.0
        for r in rows:
            by_dev[r.device_type][0] += r.consumption_kwh
            by_dev[r.device_type][1] += r.cost
            by_hour[r.hour] += r.consumption_kwh
            if 16 <= r.hour < 21 and datetime.strptime(r.date, "%Y-%m-%d").weekday() < 5:
                peak += r.consumption_kwh
        total_kwh = sum(v[0] for v in by_dev.values())
        total_cost = sum(v[1] for v in by_dev.values())
        days = len({r.date for r in rows})
        return {"start_date": start_date, "end_date": end_date, "days": days,
                "total_kwh": round(total_kwh, 1), "total_cost": round(total_cost, 2),
                "avg_daily_kwh": round(total_kwh / days, 1), "avg_daily_cost": round(total_cost / days, 2),
                "by_device": {k: {"kwh": round(v[0], 1), "cost": round(v[1], 2),
                                  "avg_price_per_kwh": round(v[1] / v[0], 3)}
                              for k, v in sorted(by_dev.items(), key=lambda kv: -kv[1][1])},
                "weekday_peak_share_pct": round(100 * peak / total_kwh, 1),
                "avg_hourly_kwh": {f"{h:02d}:00": round(by_hour[h] / days, 2) for h in sorted(by_hour)}}
    except Exception as e:  # noqa: BLE001
        return {"error": f"usage query failed: {e}"}


@tool
def query_solar_generation(start_date: str, end_date: str) -> dict:
    """Query historical rooftop solar generation between two dates (inclusive, YYYY-MM-DD).

    Data exists for 2025-06-01 to 2025-07-31. Returns total and average daily kWh, the best hours, and
    average output by weather condition.
    """
    try:
        rows = db_manager.get_generation_by_date_range(start_date, end_date)
        if not rows:
            return {"message": "No solar data in that range (history covers 2025-06-01 to 2025-07-31)."}
        days = {r.date for r in rows}
        by_hour, by_weather = defaultdict(float), defaultdict(lambda: defaultdict(float))
        for r in rows:
            by_hour[r.hour] += r.generation_kwh
            by_weather[r.weather_condition][r.date] += r.generation_kwh
        total = sum(by_hour.values())
        best = sorted(by_hour, key=by_hour.get, reverse=True)[:5]
        return {"start_date": start_date, "end_date": end_date, "days": len(days),
                "total_kwh": round(total, 1), "avg_daily_kwh": round(total / len(days), 1),
                "best_hours": [f"{h:02d}:00" for h in sorted(best)],
                "avg_daily_kwh_by_weather": {w: round(sum(v.values()) / len(v), 1) for w, v in by_weather.items()}}
    except Exception as e:  # noqa: BLE001
        return {"error": f"solar query failed: {e}"}


# --------------------------------------------------------------------------- RAG
def _load_chunks() -> List[Dict]:
    """Split each document into tip-sized chunks: one chunk per '[ID] Title' block."""
    chunks = []
    for f in sorted(DOCS_DIR.glob("*.txt")):
        text = f.read_text(encoding="utf-8")
        for block in re.split(r"\n\s*\n", text):
            block = block.strip()
            if not block:
                continue
            m = re.match(r"\[([A-Z]+-\d+)\]\s*(.*)", block)
            chunks.append({"id": f"{f.stem}:{m.group(1) if m else 'intro'}",
                           "text": block, "source": f.name,
                           "title": m.group(2).split("\n")[0] if m else f.stem})
    return chunks


def _embeddings():
    return OpenAIEmbeddings(model=EMBED_MODEL, api_key=os.getenv("OPENAI_API_KEY"),
                            base_url=os.getenv("OPENAI_BASE_URL"))


def get_vectorstore(rebuild: bool = False):
    """Load the persistent Chroma collection, building it from data/documents if it does not exist."""
    client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
    if rebuild:
        try:
            client.delete_collection("energy_tips")
        except Exception:  # noqa: BLE001
            pass
    col = client.get_or_create_collection("energy_tips", metadata={"hnsw:space": "cosine"})
    if col.count() == 0:
        chunks = _load_chunks()
        col.add(ids=[c["id"] for c in chunks], documents=[c["text"] for c in chunks],
                metadatas=[{"source": c["source"], "title": c["title"]} for c in chunks],
                embeddings=_embeddings().embed_documents([c["text"] for c in chunks]))
    return col


@tool
def search_energy_tips(query: str, max_results: int = 3) -> dict:
    """Search the energy-saving knowledge base (HVAC, EV, solar, storage, automation, seasonal tips).

    Args:
        query: Natural-language topic, e.g. "pre-cooling before peak rates".
        max_results: Number of tips to return (1-5).
    Returns {'query', 'results': [{'source', 'title', 'content', 'relevance'}]}. Cite the 'source' file.
    """
    try:
        col = get_vectorstore()
        k = max(1, min(int(max_results), 5))
        r = col.query(query_embeddings=[_embeddings().embed_query(query)], n_results=k)
        results = [{"source": m["source"], "title": m["title"], "content": d, "relevance": round(1 - dist, 3)}
                   for m, d, dist in zip(r["metadatas"][0], r["documents"][0], r["distances"][0])]
        return {"query": query, "results": results}
    except Exception as e:  # noqa: BLE001
        return {"error": f"tip search failed: {e}", "query": query, "results": []}


# --------------------------------------------------------------------------- calculator
@tool
def calculate_energy_savings(device_type: str, kwh_per_use: float, uses_per_month: float,
                             current_price: float, optimal_price: float,
                             upfront_cost: float = 0.0) -> dict:
    """Calculate savings from shifting a device's usage from a current rate to a cheaper rate.

    Args:
        device_type: Device name (informational), e.g. "ev_charger".
        kwh_per_use: Energy per run/charge in kWh.
        uses_per_month: How many runs per month.
        current_price / optimal_price: $/kWh now vs after shifting (use 0 for direct solar).
        upfront_cost: Optional one-off cost (e.g. smart plug, battery) for ROI/payback.
    Returns per-use, monthly and annual dollar savings, percentage saved, CO2 impact and payback months.
    """
    try:
        per_use = kwh_per_use * (current_price - optimal_price)
        monthly = per_use * uses_per_month
        res = {"device_type": device_type,
               "cost_now_per_use": round(kwh_per_use * current_price, 2),
               "cost_optimized_per_use": round(kwh_per_use * optimal_price, 2),
               "savings_per_use": round(per_use, 2), "monthly_savings": round(monthly, 2),
               "annual_savings": round(monthly * 12, 2),
               "percent_saved": round(100 * (current_price - optimal_price) / current_price, 1) if current_price else 0.0,
               "monthly_kwh_shifted": round(kwh_per_use * uses_per_month, 1)}
        if optimal_price == 0:   # direct solar self-consumption avoids grid energy
            res["monthly_co2_avoided_kg"] = round(kwh_per_use * uses_per_month * GRID_CO2_KG_PER_KWH, 1)
        if upfront_cost > 0:
            res["payback_months"] = round(upfront_cost / monthly, 1) if monthly > 0 else None
        return res
    except Exception as e:  # noqa: BLE001
        return {"error": f"savings calculation failed: {e}"}


def get_all_tools() -> List:
    return [get_weather_forecast, get_electricity_prices, query_energy_usage,
            query_solar_generation, search_energy_tips, calculate_energy_savings]
