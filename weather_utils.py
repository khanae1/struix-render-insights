"""
Shared Open-Meteo weather fetcher + Philippine calendar feature builder
for STRUIX POS demand forecasting (Amazon Chronos) and daily Gemini insights.

Uses only the Python standard library so Render stays lightweight with zero
extra HTTP/scientific dependencies.
"""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from calendar import monthrange
from datetime import date, timedelta
from typing import Any

OPEN_METEO_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
OPEN_METEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

DAILY_WEATHER_FIELDS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_max",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "weather_code",
]

WEATHER_COVARIATE_COLS = [
    "temperature_2m_max",
    "temperature_2m_min",
    "apparent_temperature_max",
    "precipitation_sum",
    "rain_sum",
    "precipitation_hours",
    "weather_code",
    "is_rainy",
    "is_heavy_rain",
    "is_hot",
]

CALENDAR_COVARIATE_COLS = [
    "dow",
    "dow_sin",
    "dow_cos",
    "is_weekend",
    "month_sin",
    "month_cos",
    "day_of_month",
    "is_ph_payday",
    "is_ph_payday_window",
    "is_ph_holiday",
]

# Fixed major Philippine regular & special non-working holidays (month, day)
PH_FIXED_HOLIDAYS = {
    (1, 1),    # New Year's Day
    (4, 9),    # Araw ng Kagitingan
    (5, 1),    # Labor Day
    (6, 12),   # Independence Day
    (8, 21),   # Ninoy Aquino Day
    (11, 1),   # All Saints' Day
    (11, 2),   # All Souls' Day
    (11, 30),  # Bonifacio Day
    (12, 8),   # Immaculate Conception
    (12, 24),  # Christmas Eve
    (12, 25),  # Christmas Day
    (12, 30),  # Rizal Day
    (12, 31),  # Last Day of the Year
}

# Sensible tropical fallback values used ONLY if an individual day is null in Open-Meteo
DEFAULT_WEATHER_VALUES = {
    "temperature_2m_max": 31.0,
    "temperature_2m_min": 24.5,
    "apparent_temperature_max": 35.0,
    "precipitation_sum": 0.0,
    "rain_sum": 0.0,
    "precipitation_hours": 0.0,
    "weather_code": 1.0,
}

# Thresholds tuned for Philippine tropical climate
RAINY_MM_THRESHOLD = 2.0
HEAVY_RAIN_MM_THRESHOLD = 10.0
HOT_TEMP_C_THRESHOLD = 33.0

_WEATHER_CACHE: dict[tuple[float, float, str, str, str], tuple[dict[str, dict[str, Any]], bool, str | None]] = {}


def wmo_code_to_label(code: float | int | None) -> str:
    """Convert WMO weather interpretation code into a plain-English label."""
    if code is None:
        return "Unknown"
    c = int(round(float(code)))
    if c == 0:
        return "Clear"
    if c in (1, 2):
        return "Partly Cloudy"
    if c == 3:
        return "Overcast"
    if c in (45, 48):
        return "Foggy"
    if c in (51, 53, 55, 56, 57):
        return "Drizzle"
    if c in (61, 63, 66):
        return "Rain"
    if c in (65, 67):
        return "Heavy Rain"
    if c in (71, 73, 75, 77, 85, 86):
        return "Snow"
    if c in (80, 81):
        return "Rain Showers"
    if c == 82:
        return "Heavy Showers"
    if c in (95, 96, 99):
        return "Thunderstorm"
    return "Cloudy"


def _is_payday(d: date) -> bool:
    last_day = monthrange(d.year, d.month)[1]
    return d.day == 15 or d.day == last_day or (last_day == 31 and d.day == 30)


def build_calendar_features(d: date) -> dict[str, float]:
    """Build deterministic date, seasonality, and Philippine payday/holiday features."""
    dow = d.weekday()  # Mon=0 .. Sun=6
    month = d.month
    payday = _is_payday(d)
    payday_window = payday or _is_payday(d - timedelta(days=1)) or _is_payday(d + timedelta(days=1))
    holiday = (d.month, d.day) in PH_FIXED_HOLIDAYS

    return {
        "dow": float(dow),
        "dow_sin": math.sin(2.0 * math.pi * dow / 7.0),
        "dow_cos": math.cos(2.0 * math.pi * dow / 7.0),
        "is_weekend": 1.0 if dow >= 5 else 0.0,
        "month_sin": math.sin(2.0 * math.pi * (month - 1) / 12.0),
        "month_cos": math.cos(2.0 * math.pi * (month - 1) / 12.0),
        "day_of_month": float(d.day),
        "is_ph_payday": 1.0 if payday else 0.0,
        "is_ph_payday_window": 1.0 if payday_window else 0.0,
        "is_ph_holiday": 1.0 if holiday else 0.0,
    }


def _http_get_json(base_url: str, params: dict[str, Any], timeout: int = 15) -> dict[str, Any]:
    query = urllib.parse.urlencode(params)
    url = f"{base_url}?{query}"
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "STRUIX-POS-Insights/3.0"},
        method="GET",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8")
    return json.loads(raw)


def _merge_open_meteo_daily(target: dict[str, dict[str, float | None]], payload: dict[str, Any]) -> None:
    daily = payload.get("daily")
    if not isinstance(daily, dict):
        return
    times = daily.get("time") or []
    for idx, day_str in enumerate(times):
        key = str(day_str)[:10]
        rec = target.setdefault(key, {})
        for field in DAILY_WEATHER_FIELDS:
            vals = daily.get(field)
            if isinstance(vals, list) and idx < len(vals) and vals[idx] is not None:
                try:
                    rec[field] = float(vals[idx])
                except (TypeError, ValueError):
                    pass


def _finalize_weather_series(
    raw_by_day: dict[str, dict[str, float | None]],
    start_date: date,
    end_date: date,
) -> dict[str, dict[str, Any]]:
    """
    Reindex onto the continuous [start_date .. end_date] calendar grid,
    forward-fill then backward-fill sparse gaps, and derive climate flags.
    """
    days: list[str] = []
    cur = start_date
    while cur <= end_date:
        days.append(cur.isoformat())
        cur += timedelta(days=1)

    grid: list[dict[str, float | None]] = []
    raw_present_flags: list[bool] = []
    for key in days:
        src = raw_by_day.get(key, {})
        has_real = any(
            src.get(f) is not None for f in ("temperature_2m_max", "precipitation_sum", "weather_code")
        )
        raw_present_flags.append(has_real)
        grid.append({f: src.get(f) for f in DAILY_WEATHER_FIELDS})

    for field in DAILY_WEATHER_FIELDS:
        # Forward fill
        last_val: float | None = None
        for row in grid:
            if row[field] is not None and math.isfinite(row[field]):
                last_val = row[field]
            elif last_val is not None:
                row[field] = last_val
        # Backward fill leading gaps
        next_val: float | None = None
        for row in reversed(grid):
            if row[field] is not None and math.isfinite(row[field]):
                next_val = row[field]
            elif next_val is not None:
                row[field] = next_val
            else:
                row[field] = DEFAULT_WEATHER_VALUES[field]

    out: dict[str, dict[str, Any]] = {}
    for key, row, has_real in zip(days, grid, raw_present_flags):
        precip = max(0.0, float(row["precipitation_sum"] or 0.0))
        rain = max(0.0, float(row["rain_sum"] or 0.0))
        tmax = float(row["temperature_2m_max"] or DEFAULT_WEATHER_VALUES["temperature_2m_max"])
        tmin = float(row["temperature_2m_min"] or DEFAULT_WEATHER_VALUES["temperature_2m_min"])
        app_max = float(row["apparent_temperature_max"] or tmax)
        precip_hrs = max(0.0, float(row["precipitation_hours"] or 0.0))
        wcode = float(row["weather_code"] if row["weather_code"] is not None else 1.0)
        eff_rain = max(precip, rain)

        out[key] = {
            "temperature_2m_max": round(tmax, 2),
            "temperature_2m_min": round(tmin, 2),
            "apparent_temperature_max": round(app_max, 2),
            "precipitation_sum": round(precip, 2),
            "rain_sum": round(rain, 2),
            "precipitation_hours": round(precip_hrs, 2),
            "weather_code": wcode,
            "is_rainy": 1.0 if eff_rain >= RAINY_MM_THRESHOLD else 0.0,
            "is_heavy_rain": 1.0 if eff_rain >= HEAVY_RAIN_MM_THRESHOLD else 0.0,
            "is_hot": 1.0 if tmax >= HOT_TEMP_C_THRESHOLD else 0.0,
            "label": wmo_code_to_label(wcode),
            "is_estimated": not has_real,
        }
    return out


def fetch_branch_weather(
    latitude: float | None,
    longitude: float | None,
    start_date: date,
    end_date: date,
    today: date,
    tz_name: str = "Asia/Manila",
    timeout: int = 15,
) -> tuple[dict[str, dict[str, Any]], bool, str | None]:
    """
    Fetch seamless daily weather (historical + forecast) from Open-Meteo for a branch.

    Returns (weather_by_iso_date, has_weather, error_message).
    Uses a single /v1/forecast request when history is within 85 days, and stitches
    /v1/archive + /v1/forecast (to bridge the Archive API's ~5-day delay) for longer spans.
    """
    if latitude is None or longitude is None:
        return {}, False, "Branch latitude/longitude not set"

    try:
        lat = float(latitude)
        lon = float(longitude)
    except (TypeError, ValueError):
        return {}, False, "Invalid branch latitude/longitude"

    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or (lat == 0.0 and lon == 0.0):
        return {}, False, "Branch coordinates out of range"

    tz = (tz_name or "Asia/Manila").strip() or "Asia/Manila"
    cache_key = (round(lat, 3), round(lon, 3), tz, start_date.isoformat(), end_date.isoformat())
    if cache_key in _WEATHER_CACHE:
        return _WEATHER_CACHE[cache_key]

    daily_param = ",".join(DAILY_WEATHER_FIELDS)
    raw_by_day: dict[str, dict[str, float | None]] = {}
    errors: list[str] = []
    days_back = max(0, (today - start_date).days)
    forecast_days = max(1, min(16, (end_date - today).days + 2))

    # 1. For history older than 85 days, pull from Open-Meteo Historical Archive API
    if days_back > 85:
        archive_end = min(end_date, today - timedelta(days=5))
        if start_date <= archive_end:
            try:
                arch_payload = _http_get_json(
                    OPEN_METEO_ARCHIVE_URL,
                    {
                        "latitude": round(lat, 5),
                        "longitude": round(lon, 5),
                        "start_date": start_date.isoformat(),
                        "end_date": archive_end.isoformat(),
                        "daily": daily_param,
                        "timezone": tz,
                    },
                    timeout=timeout,
                )
                _merge_open_meteo_daily(raw_by_day, arch_payload)
            except Exception as exc:
                errors.append(f"archive: {exc}")

    # 2. Fetch recent days + upcoming forecast via Open-Meteo Forecast API
    past_days = min(90, max(10, days_back + 1)) if days_back <= 85 else 14
    try:
        fc_payload = _http_get_json(
            OPEN_METEO_FORECAST_URL,
            {
                "latitude": round(lat, 5),
                "longitude": round(lon, 5),
                "past_days": past_days,
                "forecast_days": forecast_days,
                "daily": daily_param,
                "timezone": tz,
            },
            timeout=timeout,
        )
        _merge_open_meteo_daily(raw_by_day, fc_payload)
    except Exception as exc:
        errors.append(f"forecast: {exc}")
        # Lighter retry without past_days if the combined forecast request timed out
        try:
            retry_payload = _http_get_json(
                OPEN_METEO_FORECAST_URL,
                {
                    "latitude": round(lat, 5),
                    "longitude": round(lon, 5),
                    "forecast_days": forecast_days,
                    "daily": daily_param,
                    "timezone": tz,
                },
                timeout=max(timeout, 15),
            )
            _merge_open_meteo_daily(raw_by_day, retry_payload)
        except Exception as exc2:
            errors.append(f"forecast_retry: {exc2}")

    if not raw_by_day:
        result = ({}, False, " | ".join(errors) or "Empty Open-Meteo response")
        _WEATHER_CACHE[cache_key] = result
        return result

    finalized = _finalize_weather_series(raw_by_day, start_date, end_date)
    err = " | ".join(errors) if errors else None
    result = (finalized, True, err)
    _WEATHER_CACHE[cache_key] = result
    return result
