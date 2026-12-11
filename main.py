import json
import math
import os
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from pydantic import BaseModel
from supabase import create_client

from weather_utils import (
    HOT_TEMP_C_THRESHOLD,
    RAINY_MM_THRESHOLD,
    fetch_branch_weather,
)

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip()
STRUIX_API_SECRET = os.getenv("STRUIX_API_SECRET", "").strip()

PHT_TZ = timezone(timedelta(hours=8))
CANCELLED_STATUSES = {"cancelled", "canceled", "void", "voided", "refunded"}
MAX_HISTORY_DAYS = 730

app = FastAPI(title="STRUIX Plain-English Insights API (Render)", version="3.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PLAIN_ENGLISH_RULES = (
    "You are STRUIX Insights, a helpful, down-to-earth restaurant coach talking directly to a busy store owner or shift manager. "
    "Explain what needs attention today in SUPER SIMPLE, everyday English.\n"
    "Strict writing rules:\n"
    "- Write at a 6th-grade reading level. Anyone on the kitchen or counter team must understand it in 2 seconds.\n"
    "- NEVER use corporate or textbook jargon! BANNED words: 'usage', 'predicted', 'forecasted', 'replenishment', 'velocity', 'trajectory', "
    "'depletion', 'optimize', 'optimization', 'mitigate', 'leverage', 'utilize', 'discrepancy', 'fluctuation', 'procurement', 'capitalize', 'units', 'covariate'.\n"
    "- ALWAYS use whole numbers for dish/order counts (e.g. '24 orders', NEVER '23.5 units').\n"
    "- When DATA includes upcoming rain/hot days (`branch_weather_next_7d`), historical weather sellers (`weather_product_patterns`), "
    "or rush hours (`peak_order_hours`), weave the most helpful weather or shift-timing tip naturally into your ideas (never fabricate weather or correlations not present in DATA).\n"
    "- For EVERY low-stock or out-of-stock ingredient, ALWAYS include ALL THREE details from DATA: "
    "(1) exact stock left (`current_stock` + `unit`), (2) exact amount to buy (`recommended_restock_qty` + `unit`), and (3) when it is needed (`needed_by`). "
    "Example: 'Only 4 pcs left — buy at least 16 pcs before Wednesday to cover this week.'\n"
    "- NEVER quote a % spike if `pct_change_vs_28d_avg` is null (small volume); use actual order counts instead (e.g. 'sold 17 this week vs 6 normal').\n"
    "- NEVER use snake_case tags like 'waste_reduction' or 'weather_prep'; always write clean human labels like 'Weather Prep', 'Reduce Waste', 'Save Prep Time', 'Boost Sales'.\n"
    "- NEVER invent stock numbers, restock quantities, weather, or product names not in DATA.\n"
    "- NEVER mention 'Gemini', 'Chronos', 'AI', or 'model' in any title or label.\n"
)


class RunInsightsRequest(BaseModel):
    company_id: str


def _recipe_to_stock_divisor(recipe_unit: str, stock_unit: str, conv_factor=None) -> float:
    """Returns divisor to convert recipe_unit -> stock_unit (e.g. g->kg = 1000, ml->L = 1000)."""
    try:
        cf = float(conv_factor) if conv_factor is not None else 0.0
        if cf > 1.0:
            return cf
    except (TypeError, ValueError):
        pass
    ru = (recipe_unit or "").strip().lower()
    su = (stock_unit or "").strip().lower()
    if ru == su or not ru or not su:
        return 1.0
    if ru in ("g", "gm", "gms", "gram", "grams") and su in ("kg", "kgs", "kilogram", "kilograms"):
        return 1000.0
    if ru in ("ml", "milliliter", "milliliters", "millilitre", "millilitres") and su in (
        "l",
        "lt",
        "ltr",
        "liter",
        "liters",
        "litre",
        "litres",
    ):
        return 1000.0
    if ru in ("mg",) and su in ("g", "gram", "grams"):
        return 1000.0
    if ru in ("mg",) and su in ("kg", "kilogram", "kilograms"):
        return 1000000.0
    return 1.0


def _num(val: Any, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _parse_iso_to_pht_dt(raw_ts: Any) -> datetime | None:
    if not raw_ts:
        return None
    s = str(raw_ts).strip()
    if not s:
        return None
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(PHT_TZ)
    except Exception:
        try:
            d = date.fromisoformat(s[:10])
            return datetime(d.year, d.month, d.day, 12, 0, tzinfo=PHT_TZ)
        except Exception:
            return None


def _hour_label(hour: int) -> str:
    h = hour % 24
    suffix = "AM" if h < 12 else "PM"
    h12 = 12 if h % 12 == 0 else h % 12
    return f"{h12} {suffix}"


def _daypart_name(hour: int) -> str:
    if 6 <= hour < 11:
        return "Morning (6-11 AM)"
    if 11 <= hour < 14:
        return "Lunch (11 AM-2 PM)"
    if 14 <= hour < 18:
        return "Afternoon (2-6 PM)"
    if 18 <= hour < 22:
        return "Dinner (6-10 PM)"
    return "Late Night (10 PM-6 AM)"


def _load_company_branches(sb, company_id: str) -> list[dict]:
    for cols in (
        "id, branch_name, location, latitude, longitude, timezone, inventory_type",
        "id, branch_name, location, latitude, longitude, inventory_type",
        "id, branch_name, location, inventory_type",
    ):
        try:
            return (
                sb.table("branches")
                .select(cols)
                .eq("company_id", company_id)
                .eq("is_active", True)
                .execute()
                .data
                or []
            )
        except Exception:
            continue
    return []


def _load_sales_and_hours(
    sb,
    branch_ids: list[str],
    pht_today: date,
) -> tuple[list[dict], list[dict], dict[str, Any], int]:
    """
    Loads historical daily product sales (capped at MAX_HISTORY_DAYS) merged with
    live completed `transactions` + `transaction_items`, plus hourly/daypart order peaks.
    """
    min_date = pht_today - timedelta(days=MAX_HISTORY_DAYS)
    min_iso = min_date.isoformat()
    today_iso = pht_today.isoformat()
    since_28d_iso = (pht_today - timedelta(days=27)).isoformat()

    existing_map: dict[tuple[str, str, str], dict] = {}
    try:
        offset = 0
        page_size = 1000
        while offset < 50000:
            rows = (
                sb.table("ai_daily_product_sales")
                .select("branch_id, product_id, sale_date, units_sold")
                .in_("branch_id", branch_ids)
                .gte("sale_date", min_iso)
                .lte("sale_date", today_iso)
                .range(offset, offset + page_size - 1)
                .execute()
                .data
                or []
            )
            if not rows:
                break
            for r in rows:
                bid = str(r.get("branch_id") or "").strip()
                pid = str(r.get("product_id") or "").strip()
                sdate = str(r.get("sale_date") or "")[:10]
                if bid and pid and sdate:
                    existing_map[(bid, pid, sdate)] = {
                        "branch_id": bid,
                        "product_id": pid,
                        "sale_date": sdate,
                        "units_sold": _num(r.get("units_sold")),
                    }
            if len(rows) < page_size:
                break
            offset += page_size
    except Exception as exc:
        print(f"[STRUIX AI] Existing ai_daily_product_sales read warning: {exc}")

    live_totals: dict[tuple[str, str, str], float] = defaultdict(float)
    hour_counts: dict[int, int] = defaultdict(int)
    daypart_counts: dict[str, int] = defaultdict(int)
    tx_meta: dict[str, tuple[str, str]] = {}

    min_utc_iso = datetime(min_date.year, min_date.month, min_date.day, tzinfo=timezone.utc).isoformat()
    try:
        offset = 0
        page_size = 1000
        while offset < 50000:
            batch = (
                sb.table("transactions")
                .select("id, branch_id, created_at, status")
                .in_("branch_id", branch_ids)
                .gte("created_at", min_utc_iso)
                .range(offset, offset + page_size - 1)
                .execute()
                .data
                or []
            )
            if not batch:
                break
            for tx in batch:
                st = str(tx.get("status") or "").strip().lower()
                if st in CANCELLED_STATUSES:
                    continue
                tid = str(tx.get("id") or "").strip()
                bid = str(tx.get("branch_id") or "").strip()
                dt_pht = _parse_iso_to_pht_dt(tx.get("created_at"))
                if not tid or not bid or dt_pht is None:
                    continue
                sdate_obj = dt_pht.date()
                if sdate_obj < min_date or sdate_obj > pht_today:
                    continue
                tx_meta[tid] = (bid, sdate_obj.isoformat())
                hour_counts[dt_pht.hour] += 1
                daypart_counts[_daypart_name(dt_pht.hour)] += 1
            if len(batch) < page_size:
                break
            offset += page_size

        tx_ids = list(tx_meta.keys())
        for i in range(0, len(tx_ids), 250):
            slice_ids = tx_ids[i : i + 250]
            item_rows = (
                sb.table("transaction_items")
                .select("transaction_id, product_id, quantity")
                .in_("transaction_id", slice_ids)
                .execute()
                .data
                or []
            )
            for item in item_rows:
                tid = str(item.get("transaction_id") or "").strip()
                meta = tx_meta.get(tid)
                pid = str(item.get("product_id") or "").strip()
                if not meta or not pid:
                    continue
                qty = _num(item.get("quantity"), 1.0)
                if qty <= 0:
                    continue
                live_totals[(meta[0], pid, meta[1])] += qty
    except Exception as exc:
        print(f"[STRUIX AI] Live transactions read warning: {exc}")

    for key, qty in live_totals.items():
        prev = existing_map.get(key, {}).get("units_sold", 0.0)
        existing_map[key] = {
            "branch_id": key[0],
            "product_id": key[1],
            "sale_date": key[2],
            "units_sold": round(max(prev, qty), 2),
        }

    history_rows = list(existing_map.values())
    sales_28d = [r for r in history_rows if str(r.get("sale_date") or "")[:10] >= since_28d_iso]

    total_tx = sum(hour_counts.values())
    peak_info: dict[str, Any] = {}
    if total_tx >= 5:
        top_hours = sorted(hour_counts.items(), key=lambda kv: -kv[1])[:3]
        peak_info = {
            "total_completed_orders_analyzed": total_tx,
            "busiest_hours": [f"{_hour_label(h)} ({cnt} orders)" for h, cnt in top_hours],
            "daypart_share_pct": {
                dp: round((cnt / total_tx) * 100.0)
                for dp, cnt in sorted(daypart_counts.items(), key=lambda kv: -kv[1])
            },
        }

    return history_rows, sales_28d, peak_info, len(history_rows)


def _read_saved_chronos_forecasts(
    sb,
    branch_ids: list[str],
    pht_today: date,
) -> tuple[dict[str, float], float, str | None, int]:
    """
    Read pre-computed Amazon Chronos forecasts from Supabase `ai_forecasts`.
    Never overwrites `ai_forecasts` with rule-based math.
    Returns (next7_units_by_product_id, total_next7_orders, method_name, row_count).
    """
    today_iso = pht_today.isoformat()
    tomorrow_iso = (pht_today + timedelta(days=1)).isoformat()
    end_7d_iso = (pht_today + timedelta(days=7)).isoformat()

    try:
        rows = (
            sb.table("ai_forecasts")
            .select("branch_id, product_id, forecast_date, units_p50, method, generated_at")
            .in_("branch_id", branch_ids)
            .gte("forecast_date", today_iso)
            .lte("forecast_date", end_7d_iso)
            .limit(10000)
            .execute()
            .data
            or []
        )
    except Exception as exc:
        print(f"[STRUIX AI] ai_forecasts read warning: {exc}")
        return {}, 0.0, None, 0

    by_product: dict[str, float] = defaultdict(float)
    total_next7 = 0.0
    method_counts: dict[str, int] = defaultdict(int)

    for r in rows:
        pid = str(r.get("product_id") or "").strip()
        fdate = str(r.get("forecast_date") or "")[:10]
        p50 = max(0.0, _num(r.get("units_p50")))
        m = str(r.get("method") or "").strip()
        if m:
            method_counts[m] += 1
        # Sum strictly the next 7 upcoming days (tomorrow .. +7d)
        if fdate >= tomorrow_iso:
            total_next7 += p50
            if pid:
                by_product[pid] += p50

    primary_method = max(method_counts.items(), key=lambda kv: kv[1])[0] if method_counts else None
    return dict(by_product), round(total_next7, 1), primary_method, len(rows)


def _analyze_branch_weather_patterns(
    branches: list[dict],
    history_rows: list[dict],
    prod_name_by_id: dict[str, str],
    pht_today: date,
) -> tuple[list[dict], list[dict], int]:
    """
    Fetch Open-Meteo historical + next-7-day weather for branches with coordinates
    and compute observed rainy-vs-dry and hot-vs-mild product shifts across full history.
    """
    branch_dates: dict[str, list[date]] = defaultdict(list)
    sales_lookup: dict[tuple[str, str, str], float] = defaultdict(float)
    branch_products: dict[str, set[str]] = defaultdict(set)

    for r in history_rows:
        bid = str(r.get("branch_id") or "")
        pid = str(r.get("product_id") or "")
        sdate = str(r.get("sale_date") or "")[:10]
        u = _num(r.get("units_sold"))
        if not bid or not pid or not sdate or u <= 0:
            continue
        try:
            branch_dates[bid].append(date.fromisoformat(sdate))
        except ValueError:
            continue
        sales_lookup[(bid, pid, sdate)] += u
        branch_products[bid].add(pid)

    forecast_end = pht_today + timedelta(days=7)
    yesterday = pht_today - timedelta(days=1)
    upcoming_summaries: list[dict] = []
    patterns: list[dict] = []
    linked_count = 0

    for b in branches:
        bid = str(b.get("id") or "")
        bname = str(b.get("branch_name") or "Branch").strip()
        lat = b.get("latitude")
        lon = b.get("longitude")
        tz_name = str(b.get("timezone") or "Asia/Manila")
        if lat is None or lon is None:
            continue

        earliest = min(branch_dates[bid]) if branch_dates[bid] else (pht_today - timedelta(days=14))
        weather_by_day, has_weather, _ = fetch_branch_weather(
            latitude=lat,
            longitude=lon,
            start_date=earliest,
            end_date=forecast_end,
            today=pht_today,
            tz_name=tz_name,
            timeout=12,
        )
        if not has_weather:
            continue

        linked_count += 1
        next_days = []
        rainy_upcoming = 0
        hot_upcoming = 0
        for offset in range(0, 8):
            d = pht_today + timedelta(days=offset)
            iso = d.isoformat()
            w = weather_by_day.get(iso)
            if not w:
                continue
            rain_mm = round(max(w["precipitation_sum"], w["rain_sum"]), 1)
            if offset >= 1 and rain_mm >= RAINY_MM_THRESHOLD:
                rainy_upcoming += 1
            if offset >= 1 and w["temperature_2m_max"] >= HOT_TEMP_C_THRESHOLD:
                hot_upcoming += 1
            next_days.append(
                {
                    "date": iso,
                    "day": "Today" if offset == 0 else d.strftime("%a"),
                    "condition": w["label"],
                    "high_c": round(w["temperature_2m_max"]),
                    "low_c": round(w["temperature_2m_min"]),
                    "rain_mm": rain_mm,
                }
            )

        upcoming_summaries.append(
            {
                "branch": bname,
                "rainy_days_next_7d": rainy_upcoming,
                "hot_days_next_7d": hot_upcoming,
                "daily": next_days,
            }
        )

        # Compare product daily averages across actual historical calendar days by climate
        if not branch_dates[bid] or earliest > yesterday:
            continue
        rainy_days: list[str] = []
        dry_days: list[str] = []
        hot_days: list[str] = []
        mild_days: list[str] = []

        cur = earliest
        while cur <= yesterday:
            iso = cur.isoformat()
            w = weather_by_day.get(iso)
            if w:
                if max(w["precipitation_sum"], w["rain_sum"]) >= RAINY_MM_THRESHOLD:
                    rainy_days.append(iso)
                else:
                    dry_days.append(iso)
                if w["temperature_2m_max"] >= HOT_TEMP_C_THRESHOLD:
                    hot_days.append(iso)
                else:
                    mild_days.append(iso)
            cur += timedelta(days=1)

        for pid in branch_products[bid]:
            pname = prod_name_by_id.get(pid)
            if not pname:
                continue
            if len(rainy_days) >= 3 and len(dry_days) >= 3:
                r_avg = sum(sales_lookup.get((bid, pid, d), 0.0) for d in rainy_days) / len(rainy_days)
                d_avg = sum(sales_lookup.get((bid, pid, d), 0.0) for d in dry_days) / len(dry_days)
                diff = r_avg - d_avg
                base = max(r_avg, d_avg)
                if base >= 0.8 and abs(diff) / base >= 0.25:
                    patterns.append(
                        {
                            "branch": bname,
                            "product": pname,
                            "climate_edge": "higher on rainy days" if diff > 0 else "higher on dry days",
                            "rainy_avg_per_day": round(r_avg, 1),
                            "dry_avg_per_day": round(d_avg, 1),
                            "sample_days": f"{len(rainy_days)} rainy, {len(dry_days)} dry",
                            "_score": abs(diff),
                        }
                    )
            if len(hot_days) >= 3 and len(mild_days) >= 3:
                h_avg = sum(sales_lookup.get((bid, pid, d), 0.0) for d in hot_days) / len(hot_days)
                m_avg = sum(sales_lookup.get((bid, pid, d), 0.0) for d in mild_days) / len(mild_days)
                diff = h_avg - m_avg
                base = max(h_avg, m_avg)
                if base >= 0.8 and abs(diff) / base >= 0.25:
                    patterns.append(
                        {
                            "branch": bname,
                            "product": pname,
                            "climate_edge": "higher on hot days (33C+)" if diff > 0 else "higher on cooler days",
                            "hot_avg_per_day": round(h_avg, 1),
                            "cooler_avg_per_day": round(m_avg, 1),
                            "sample_days": f"{len(hot_days)} hot, {len(mild_days)} cooler",
                            "_score": abs(diff),
                        }
                    )

    patterns.sort(key=lambda x: -x["_score"])
    cleaned_patterns = [{k: v for k, v in p.items() if k != "_score"} for p in patterns[:10]]
    return upcoming_summaries, cleaned_patterns, linked_count


def _build_fallback_ai_brief(
    product_facts: list[dict],
    ingredient_estimates: list[dict],
    total_next7_orders: float,
) -> dict:
    """Plain-English fallback brief if Gemini API is unreachable."""
    top = product_facts[0] if product_facts else None
    out_items = [x for x in ingredient_estimates if x.get("status") == "out_of_stock"]
    low_items = [x for x in ingredient_estimates if x.get("status") == "low_stock"]

    if out_items:
        status = "action_needed"
        headline = f"{len(out_items)} ingredient(s) are out of stock today — restock before service."
    elif low_items:
        status = "action_needed"
        headline = f"{len(low_items)} ingredient(s) are running low — plan a restock soon."
    elif top and top.get("product"):
        status = "opportunity"
        exp_txt = f" (~{int(round(total_next7_orders))} orders expected next 7 days)" if total_next7_orders > 0 else ""
        headline = f"{top['product']} led your menu with {int(round(top.get('last7_units', 0)))} orders this week{exp_txt}."
    else:
        status = "stable"
        headline = "Operations are steady today with no urgent stock alerts."

    recs = []
    for ing in (out_items + low_items)[:5]:
        cur = ing.get("current_stock", 0)
        u = ing.get("unit", "pcs")
        qty = ing.get("recommended_restock_qty", 0)
        when = ing.get("needed_by", "this week")
        recs.append(
            {
                "product": ing.get("ingredient") or "Ingredient",
                "category": "Restock",
                "severity": "high" if ing.get("status") == "out_of_stock" else "medium",
                "summary": f"Only {cur} {u} left in stock.",
                "suggested_action": f"Buy at least {qty} {u} {when} to cover the next 7 days.",
            }
        )

    ideas = []
    if top and top.get("product"):
        ideas.append(
            {
                "title": f"Prep ahead for {top['product']}",
                "idea": f"{top['product']} led sales with {int(round(top.get('last7_units', 0)))} orders over the past 7 days. Keep extra prep ready ahead of your busiest hours.",
                "impact_tag": "Boost Sales",
            }
        )

    return {
        "status": status,
        "headline": headline,
        "strategic_ideas": ideas,
        "recommendations": recs,
    }


def _call_gemini_with_fallback(prompt: str) -> tuple[dict | None, str | None, str | None]:
    if not GEMINI_API_KEY:
        return None, None, "GEMINI_API_KEY not configured"

    candidates: list[str] = []
    for m in (
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemini-3.6-flash",
        GEMINI_MODEL,
        GEMINI_FALLBACK_MODEL,
    ):
        if m and m not in candidates and not m.startswith("gemini-2.5-"):
            candidates.append(m)

    client = genai.Client(api_key=GEMINI_API_KEY)
    errors: list[str] = []
    for model_name in candidates:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            raw_text = (resp.text or "").strip()
            if raw_text.startswith("```"):
                raw_text = raw_text.strip("`").strip()
                if raw_text.lower().startswith("json"):
                    raw_text = raw_text[4:].strip()
            parsed = json.loads(raw_text)
            if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
                parsed = parsed[0]
            if isinstance(parsed, dict):
                return parsed, model_name, None
            errors.append(f"{model_name}: unexpected JSON type {type(parsed).__name__}")
        except Exception as exc:
            errors.append(f"{model_name}: {exc}")
            print(f"[STRUIX AI] Gemini call failed on {model_name}: {exc}")
            continue
    return None, None, " | ".join(errors) if errors else "No Gemini models succeeded"


def _run_company_insights(sb, company_id: str) -> dict:
    branches = _load_company_branches(sb, company_id)
    if not branches:
        return {"status": "no_branches", "company_id": company_id}

    branch_ids = [b["id"] for b in branches]
    adv_branch_ids = {
        str(b["id"])
        for b in branches
        if str(b.get("inventory_type") or "").strip().lower() == "advance"
    }

    now_utc = datetime.now(timezone.utc)
    pht_now = now_utc.astimezone(PHT_TZ)
    pht_today = pht_now.date()
    as_of_date = pht_today.isoformat()
    since_7d_iso = (pht_today - timedelta(days=6)).isoformat()

    ingredients = (
        sb.table("ingredients")
        .select("id, branch_id, name, current_stock, stock_unit, recipe_unit, conversion_factor, low_stock_threshold")
        .in_("branch_id", branch_ids)
        .execute()
        .data
        or []
    )
    products = (
        sb.table("products")
        .select("id, branch_id, name, current_stock, low_stock_threshold, price, product_type, is_deleted")
        .in_("branch_id", branch_ids)
        .execute()
        .data
        or []
    )
    prod_ids = [p["id"] for p in products if p.get("id")]
    prod_name_by_id = {str(p["id"]): str(p.get("name") or "Menu Item") for p in products if p.get("id")}

    # Step 1: Load historical POS sales + hourly/daypart peaks
    history_sales, sales_28d, peak_hours, sales_rows_read = _load_sales_and_hours(
        sb=sb,
        branch_ids=branch_ids,
        pht_today=pht_today,
    )

    # Step 2: Read pre-computed Amazon Chronos forecasts saved in `ai_forecasts`
    fc_next7_by_pid, total_next7_orders, forecast_method, forecast_rows_read = _read_saved_chronos_forecasts(
        sb=sb,
        branch_ids=branch_ids,
        pht_today=pht_today,
    )

    # Step 3: Fetch Open-Meteo weather (next 7d forecast + observed historical rainy/hot product shifts)
    upcoming_weather, weather_patterns, weather_branches_linked = _analyze_branch_weather_patterns(
        branches=branches,
        history_rows=history_sales,
        prod_name_by_id=prod_name_by_id,
        pht_today=pht_today,
    )

    recipes = []
    if prod_ids:
        try:
            recipes = (
                sb.table("product_ingredients")
                .select("product_id, ingredient_id, quantity")
                .in_("product_id", prod_ids)
                .execute()
                .data
                or []
            )
        except Exception:
            recipes = []

    recipe_pids = {str(r["product_id"]) for r in recipes if r.get("product_id")}

    units_7d = defaultdict(float)
    units_28d = defaultdict(float)
    for s in sales_28d:
        pid = str(s.get("product_id") or "")
        if not pid:
            continue
        u = _num(s.get("units_sold"))
        units_28d[pid] += u
        if str(s.get("sale_date") or "")[:10] >= since_7d_iso:
            units_7d[pid] += u

    product_facts = []
    for p in products:
        if p.get("is_deleted") is True:
            continue
        pid = str(p.get("id") or "")
        bid = str(p.get("branch_id") or "")
        ptype = str(p.get("product_type") or "").strip().lower()
        is_direct_stock = (bid not in adv_branch_ids) or (ptype in ("commercialized", "direct", "retail"))
        cur_stk = (
            _num(p.get("current_stock"))
            if (is_direct_stock and pid not in recipe_pids and p.get("current_stock") is not None)
            else None
        )

        l7 = round(units_7d.get(pid, 0.0), 1)
        avg_wk_28 = round(units_28d.get(pid, 0.0) / 4.0, 1)
        exp7 = round(fc_next7_by_pid.get(pid, 0.0), 1) if pid in fc_next7_by_pid else None
        pct_vs_28d = round(((l7 - avg_wk_28) / avg_wk_28) * 100.0, 1) if avg_wk_28 >= 10.0 else None

        if l7 > 0 or avg_wk_28 > 0 or (exp7 and exp7 > 0) or (cur_stk is not None and cur_stk <= _num(p.get("low_stock_threshold"))):
            product_facts.append(
                {
                    "product": p.get("name"),
                    "current_stock": cur_stk,
                    "last7_units": int(round(l7)),
                    "avg_weekly_28d_units": int(round(avg_wk_28)),
                    "expected_next_7d_orders": int(round(exp7)) if exp7 is not None else None,
                    "pct_change_vs_28d_avg": pct_vs_28d,
                }
            )

    product_facts.sort(key=lambda x: (-(x["expected_next_7d_orders"] or 0), -x["last7_units"]))

    # 7-day ingredient need anchored on Chronos next-7d forecast when available
    usage_7d_by_ing = defaultdict(float)
    for r in recipes:
        pid = str(r.get("product_id") or "")
        iid = str(r.get("ingredient_id") or "")
        qty_per_dish = _num(r.get("quantity"))
        if pid and iid and qty_per_dish > 0:
            if pid in fc_next7_by_pid and fc_next7_by_pid[pid] > 0:
                weekly_orders = fc_next7_by_pid[pid]
            else:
                weekly_orders = max(units_7d.get(pid, 0.0), units_28d.get(pid, 0.0) / 4.0)
            usage_7d_by_ing[iid] += weekly_orders * qty_per_dish

    ingredient_estimates = []
    for ing in ingredients:
        iid = str(ing.get("id") or "")
        cur = _num(ing.get("current_stock"))
        low_thr = _num(ing.get("low_stock_threshold"))
        unit = (ing.get("stock_unit") or "units").strip()
        recipe_u = (ing.get("recipe_unit") or unit).strip()
        divisor = _recipe_to_stock_divisor(recipe_u, unit, ing.get("conversion_factor"))
        est_7d_need = usage_7d_by_ing.get(iid, 0.0) / divisor

        target_7d = max(est_7d_need * 1.25, low_thr * 2.0, low_thr + 1.0 if cur <= 0 else 0.0)
        restock_needed = max(0.0, target_7d - cur)
        restock_needed = math.ceil(restock_needed * 2.0) / 2.0 if restock_needed > 0 else 0.0

        daily_need = est_7d_need / 7.0 if est_7d_need > 0 else 0.0
        if cur <= 0:
            days_left = 0.0
            needed_by = "today (out of stock now)"
        elif daily_need > 0:
            days_left = round(cur / daily_need, 1)
            runout_date = pht_now + timedelta(days=max(1, int(days_left)))
            if days_left <= 1.0:
                needed_by = "today or tomorrow morning"
            elif days_left <= 6.0:
                needed_by = f"before {runout_date.strftime('%A')} (~{max(1, round(days_left))} days left)"
            else:
                needed_by = "this week"
        else:
            days_left = None
            needed_by = "before next busy shift"

        status_ing = "out_of_stock" if cur <= 0 else ("low_stock" if (low_thr > 0 and cur <= low_thr) else "ok")
        if status_ing != "ok" or restock_needed > 0:
            ingredient_estimates.append(
                {
                    "ingredient": ing.get("name"),
                    "status": status_ing,
                    "current_stock": int(cur) if float(cur).is_integer() else round(cur, 1),
                    "low_stock_threshold": int(low_thr) if float(low_thr).is_integer() else round(low_thr, 1),
                    "unit": unit,
                    "expected_7d_need": round(est_7d_need, 1),
                    "days_left": days_left,
                    "needed_by": needed_by,
                    "recommended_restock_qty": int(restock_needed) if restock_needed.is_integer() else restock_needed,
                }
            )

    ingredient_estimates.sort(key=lambda x: (0 if x["status"] == "out_of_stock" else 1, -x["recommended_restock_qty"]))

    payload = {
        "as_of": as_of_date,
        "branches": [b.get("branch_name") for b in branches],
        "expected_next_7d_total_orders": int(round(total_next7_orders)),
        "branch_weather_next_7d": upcoming_weather,
        "weather_product_patterns": weather_patterns,
        "peak_order_hours": peak_hours,
        "ingredient_restock_estimates": ingredient_estimates[:15],
        "product_trends": product_facts[:18],
    }

    prompt = (
        PLAIN_ENGLISH_RULES
        + "\nReturn a valid JSON object with:\n"
        + "1. 'status': 'action_needed' | 'opportunity' | 'stable' | 'no_significant_changes'\n"
        + "2. 'headline': 1 short, plain-English sentence (<=22 words)\n"
        + "3. 'strategic_ideas': 0-3 simple, practical ideas ({'title', 'idea', 'impact_tag'} — clean human tags, NO snake_case)\n"
        + "4. 'recommendations': 0-5 clear actions including exact recommended_restock_qty + unit ({'product', 'category', 'summary', 'suggested_action', 'severity'})\n\n"
        + "DATA:\n"
        + json.dumps(payload, default=str)
    )

    ai, used_model, ai_error = _call_gemini_with_fallback(prompt)
    source = "gemini"
    if ai is None:
        source = "system"
        used_model = "system-fallback"
        ai = _build_fallback_ai_brief(product_facts, ingredient_estimates, total_next7_orders)

    status = str(ai.get("status", "action_needed") or "action_needed").strip().lower()
    headline = str(ai.get("headline", "") or "").strip()
    ideas = ai.get("strategic_ideas") if isinstance(ai.get("strategic_ideas"), list) else []
    recs = ai.get("recommendations") if isinstance(ai.get("recommendations"), list) else []

    out_cnt = sum(1 for x in ingredient_estimates if x.get("status") == "out_of_stock")
    low_cnt = sum(1 for x in ingredient_estimates if x.get("status") == "low_stock")
    top_by_7d = sorted(product_facts, key=lambda x: -x["last7_units"])
    top_prod = top_by_7d[0] if top_by_7d else None
    total_last7 = sum(x.get("last7_units", 0) for x in product_facts)

    hero_metrics = []
    if top_prod and top_prod.get("product") and top_prod.get("last7_units", 0) > 0:
        hero_metrics.append(
            {
                "label": "Top Seller (7d)",
                "value": f"{top_prod['product']} ({int(round(top_prod['last7_units']))} orders)",
                "tone": "accent",
            }
        )
    if total_last7 > 0:
        hero_metrics.append(
            {
                "label": "Past 7 Days Volume",
                "value": f"{int(round(total_last7))} orders",
                "tone": "neutral",
            }
        )
    if total_next7_orders > 0:
        hero_metrics.append(
            {
                "label": "Expected Next 7 Days",
                "value": f"~{int(round(total_next7_orders))} orders",
                "tone": "accent",
            }
        )
    hero_metrics.append(
        {
            "label": "Stock Alerts",
            "value": f"{out_cnt} out · {low_cnt} low" if (out_cnt + low_cnt) > 0 else "All healthy",
            "tone": "danger" if out_cnt > 0 else ("warning" if low_cnt > 0 else "success"),
        }
    )

    alert_items = []
    for rec in recs[:5]:
        if not isinstance(rec, dict):
            continue
        sev = str(rec.get("severity") or "").strip().lower()
        tone = "danger" if sev in ("high", "critical", "urgent") else ("warning" if sev in ("medium", "moderate") else "accent")
        cat = str(rec.get("category") or "Action").strip()
        prod = str(rec.get("product") or cat).strip()
        summary = str(rec.get("summary") or "").strip()
        action = str(rec.get("suggested_action") or "").strip()
        detail = f"{summary} {action}".strip() if summary and action and action not in summary else (action or summary)
        alert_items.append(
            {
                "title": prod,
                "detail": detail,
                "tone": tone,
                "badge": "Restock" if "stock" in (cat + " " + detail).lower() else "Review",
                "tag": cat,
            }
        )

    idea_items = []
    for idea in ideas[:3]:
        if not isinstance(idea, dict):
            continue
        idea_items.append(
            {
                "title": str(idea.get("title") or "Business Idea").strip(),
                "body": str(idea.get("idea") or idea.get("body") or "").strip(),
                "tag": str(idea.get("impact_tag") or idea.get("tag") or "").strip(),
            }
        )

    blocks = [
        {
            "type": "hero_brief",
            "eyebrow": "DAILY BUSINESS BRIEF",
            "headline": headline,
            "metrics": hero_metrics,
        }
    ]
    if alert_items:
        blocks.append(
            {
                "type": "alert_list",
                "title": "What Needs Attention",
                "items": alert_items,
            }
        )
    if idea_items:
        blocks.append(
            {
                "type": "idea_list",
                "title": "Recommended Ideas",
                "items": idea_items,
            }
        )

    report_payload = {
        "headline": headline,
        "status": status,
        "strategic_ideas": ideas,
        "recommendations": recs,
        "model_used": used_model,
        "forecast_method": forecast_method,
        "weather_next_7d": upcoming_weather,
        "weather_product_patterns": weather_patterns,
        "peak_order_hours": peak_hours,
        "ui_plan": {"blocks": blocks},
    }

    analysis_row = {
        "company_id": company_id,
        "as_of_date": as_of_date,
        "engine": "gemini" if source == "gemini" else "system",
        "source": source,
        "status": status,
        "headline": headline,
        "report": report_payload,
        "generated_at": now_utc.isoformat(),
    }

    saved_table = None
    save_error = None
    try:
        sb.table("ai_analysis_reports").upsert(
            analysis_row,
            on_conflict="company_id,as_of_date",
        ).execute()
        saved_table = "ai_analysis_reports"
    except Exception as exc:
        try:
            sb.table("ai_analysis_reports").insert(analysis_row).execute()
            saved_table = "ai_analysis_reports"
        except Exception as exc2:
            save_error = f"{exc} | insert fallback: {exc2}"
            print(f"[STRUIX AI] Failed saving to ai_analysis_reports: {save_error}")

    return {
        "company_id": company_id,
        "as_of_date": as_of_date,
        "status": status,
        "headline": headline,
        "source": source,
        "model_used": used_model,
        "ai_error": ai_error,
        "sales_rows_read": sales_rows_read,
        "forecast_method": forecast_method,
        "forecast_rows_read": forecast_rows_read,
        "weather_branches_linked": weather_branches_linked,
        "weather_patterns_found": len(weather_patterns),
        "expected_next_7d_orders": int(round(total_next7_orders)),
        "saved_table": saved_table,
        "save_error": save_error,
        "generated_at": now_utc.isoformat(),
    }


@app.get("/health")
def health():
    return {
        "ok": True,
        "service": "struix-insights-api",
        "version": "3.0.0",
        "model": GEMINI_MODEL,
        "fallback_model": GEMINI_FALLBACK_MODEL,
    }


@app.post("/api/insights/run")
def run_insights(
    body: RunInsightsRequest,
    x_struix_secret: str | None = Header(default=None),
):
    if STRUIX_API_SECRET and x_struix_secret != STRUIX_API_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        raise HTTPException(status_code=500, detail="Supabase env vars not configured")

    sb = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    return _run_company_insights(sb, body.company_id)


@app.post("/api/insights/run-all")
def run_all_insights(
    x_struix_secret: str | None = Header(default=None),
):
    if STRUIX_API_SECRET and x_struix_secret != STRUIX_API_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        raise HTTPException(status_code=500, detail="Supabase env vars not configured")

    sb = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    branch_rows = (
        sb.table("branches")
        .select("company_id")
        .eq("is_active", True)
        .execute()
        .data
        or []
    )
    company_ids = sorted(
        {str(r.get("company_id") or "").strip() for r in branch_rows if r.get("company_id")}
    )

    results = []
    for cid in company_ids:
        try:
            results.append(_run_company_insights(sb, cid))
        except Exception as exc:
            print(f"[STRUIX AI] Company {cid} failed: {exc}")
            results.append({"company_id": cid, "status": "error", "error": str(exc)})

    return {
        "ok": True,
        "companies_processed": len(company_ids),
        "results": results,
    }
