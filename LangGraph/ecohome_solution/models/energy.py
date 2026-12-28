"""Database models (SQLAlchemy) and synthetic data generation for EcoHome.

All data is SYNTHETIC (fixed seed): a stand-in for real smart-meter, solar, utility-tariff and weather feeds.
"""
import hashlib
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np
from sqlalchemy import Column, Float, Integer, String, create_engine, func
from sqlalchemy.orm import declarative_base, sessionmaker

Base = declarative_base()
ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "energy_data.db"

DATA_START, DATA_END = date(2025, 6, 1), date(2025, 7, 31)   # historical window in the database
TODAY = date(2025, 8, 1)                                      # "current" date the agent works with
DEVICES = ["ev_charger", "hvac", "dishwasher", "washing_machine", "pool_pump", "water_heater"]
GRID_CO2_KG_PER_KWH = 0.40                                    # assumption: average grid intensity


class EnergyUsage(Base):
    __tablename__ = "energy_usage"
    id = Column(Integer, primary_key=True)
    timestamp = Column(String, index=True)       # 'YYYY-MM-DD HH:00'
    date = Column(String, index=True)
    hour = Column(Integer)
    device_type = Column(String, index=True)
    consumption_kwh = Column(Float)
    price_per_kwh = Column(Float)
    cost = Column(Float)


class SolarGeneration(Base):
    __tablename__ = "solar_generation"
    id = Column(Integer, primary_key=True)
    timestamp = Column(String, index=True)
    date = Column(String, index=True)
    hour = Column(Integer)
    generation_kwh = Column(Float)
    weather_condition = Column(String)
    cloud_cover = Column(Float)


# ---------- tariff + weather models (shared with tools.py) ----------
def price_per_kwh(d: date, hour: int) -> float:
    """Time-of-use tariff in $/kWh. Off-peak 23-07: 0.12; weekday peak 16-21: 0.38; otherwise 0.22."""
    if hour >= 23 or hour < 7:
        return 0.12
    if d.weekday() < 5 and 16 <= hour < 21:
        return 0.38
    return 0.22


def weather_for(d: date) -> dict:
    """Deterministic pseudo-weather for any date (used for history and for forecasts)."""
    rng = np.random.default_rng(int(hashlib.md5(d.isoformat().encode()).hexdigest()[:8], 16))
    cloud = float(rng.choice([0.05, 0.15, 0.3, 0.55, 0.8], p=[.3, .3, .2, .12, .08]))
    cond = ("sunny" if cloud < 0.2 else "partly cloudy" if cloud < 0.5
            else "cloudy" if cloud < 0.75 else "overcast/rain")
    base = 29 if d.month in (6, 7, 8) else 18
    return {"date": d.isoformat(), "condition": cond, "cloud_cover": cloud,
            "high_c": round(base + float(rng.normal(0, 3)), 1),
            "low_c": round(base - 9 + float(rng.normal(0, 2)), 1),
            "solar_factor": round(1 - 0.85 * cloud, 2)}


def solar_kw(hour: int, solar_factor: float, capacity_kw: float = 6.0) -> float:
    """Hourly output of a 6 kW rooftop array: a bell curve from 06:00 to 19:00 scaled by the weather."""
    if hour < 6 or hour > 19:
        return 0.0
    return round(capacity_kw * max(0.0, float(np.sin(np.pi * (hour - 6) / 13))) * solar_factor, 3)


# ---------- manager ----------
class DatabaseManager:
    def __init__(self, path: Path = DB_PATH):
        path.parent.mkdir(exist_ok=True, parents=True)
        self.engine = create_engine(f"sqlite:///{path}")
        self.Session = sessionmaker(bind=self.engine)

    def create_tables(self, reset: bool = False):
        if reset:
            Base.metadata.drop_all(self.engine)
        Base.metadata.create_all(self.engine)

    def get_usage_by_date_range(self, start: str, end: str, device_type: Optional[str] = None) -> List[EnergyUsage]:
        with self.Session() as s:
            q = s.query(EnergyUsage).filter(EnergyUsage.date >= start, EnergyUsage.date <= end)
            if device_type:
                q = q.filter(EnergyUsage.device_type == device_type)
            return q.all()

    def get_generation_by_date_range(self, start: str, end: str) -> List[SolarGeneration]:
        with self.Session() as s:
            return s.query(SolarGeneration).filter(SolarGeneration.date >= start,
                                                   SolarGeneration.date <= end).all()

    def counts(self) -> dict:
        with self.Session() as s:
            return {"energy_usage": s.query(func.count(EnergyUsage.id)).scalar(),
                    "solar_generation": s.query(func.count(SolarGeneration.id)).scalar()}

    def generate_sample_data(self, seed: int = 42) -> dict:
        """Populate both tables for DATA_START..DATA_END (idempotent: tables are reset first)."""
        self.create_tables(reset=True)
        rng = np.random.default_rng(seed)
        usage, solar = [], []
        d = DATA_START
        while d <= DATA_END:
            w = weather_for(d)
            use = {dev: [0.0] * 24 for dev in DEVICES}
            for hr in range(24):
                if 12 <= hr <= 20 or hr in (8, 9, 21):
                    use["hvac"][hr] = max(0.0, 0.4 + 0.12 * (w["high_c"] - 24) + rng.normal(0, .08)) \
                                      * (1.4 if 15 <= hr <= 19 else 1)
                use["water_heater"][hr] = 0.6 if hr in (6, 7, 19, 20) else 0.05
                if 12 <= hr <= 15:
                    use["pool_pump"][hr] = 1.1
            if rng.random() < 0.85:                    # EV plugged in after work -> charges during peak
                for k in range(3):
                    use["ev_charger"][18 + k] = 7.2 * (0.7 if k == 2 else 1.0)
            use["dishwasher"][20] = 1.1
            if d.weekday() in (0, 2, 5):
                use["washing_machine"][18] = 0.9
            for dev in DEVICES:
                for hr in range(24):
                    kwh = round(use[dev][hr], 3)
                    if kwh > 0:
                        p = price_per_kwh(d, hr)
                        usage.append(EnergyUsage(timestamp=f"{d} {hr:02d}:00", date=d.isoformat(), hour=hr,
                                                 device_type=dev, consumption_kwh=kwh,
                                                 price_per_kwh=p, cost=round(kwh * p, 4)))
            for hr in range(24):
                solar.append(SolarGeneration(timestamp=f"{d} {hr:02d}:00", date=d.isoformat(), hour=hr,
                                             generation_kwh=solar_kw(hr, w["solar_factor"]),
                                             weather_condition=w["condition"], cloud_cover=w["cloud_cover"]))
            d += timedelta(days=1)
        with self.Session() as s:
            s.add_all(usage + solar)
            s.commit()
        return self.counts()
