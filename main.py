import json
import math
import os
import re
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
    build_calendar_features,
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

app = FastAPI(title="STRUIX Plain-English Insights API (Render)", version="3.5.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

PLAIN_ENGLISH_RULES = (
    "You are STRUIX Insights, a sharp, practical restaurant business coach talking directly to a busy store owner or shift manager. "
    "This is a RESTAURANT BUSINESS INSIGHTS page — NOT a weather app. Lead with orders, inventory/restocks, top-selling and slow-moving dishes, "
    "rush-hour staffing, combos, prep efficiency, and reducing waste, written in SUPER SIMPLE, everyday English.\n"
    "Strict writing rules:\n"
    "- Write at a 6th-grade reading level. Anyone on the kitchen or counter team must understand it in 2 seconds.\n"
    "- NEVER use corporate or textbook jargon! BANNED words: 'usage', 'predicted', 'forecasted', 'replenishment', 'velocity', 'trajectory', "
    "'depletion', 'optimize', 'optimization', 'mitigate', 'leverage', 'utilize', 'discrepancy', 'fluctuation', 'procurement', 'capitalize', 'units', 'covariate'.\n"
    "- ALWAYS double-check every number against DATA before writing it (NEVER add extra digits — e.g. write '15 orders', NEVER '150'; write '26', NEVER '260'). Use whole numbers only, NEVER decimals like '23.5 units'.\n"
    "- Focus on TOMORROW first, plus any standout upcoming day(s) (like the busiest peak day, a big jump, a payday, or a holiday) when tomorrow itself is calm. Do NOT write a generic 'here is the whole next 7 days' recap — the Overview chart already handles the full week.\n"
    "- Treat weather strictly as a quiet background signal: NEVER give generic weather-app advice (like 'keep umbrellas handy' or 'expect steady drizzle'), "
    "NEVER create a weather KPI card (no 'Rainy Days' or temperature tiles), NEVER lead the headline with drizzle or mild rain, "
    "and NEVER fabricate weather if `background_weather_note` is missing.\n"
    "- For EVERY low-stock or out-of-stock ingredient, ALWAYS include ALL THREE details from DATA: "
    "(1) exact stock left (`current_stock` + `unit`), (2) exact amount to buy (`recommended_restock_qty` + `unit`), and (3) when it is needed (`needed_by`). "
    "Example: 'Only 4 pcs left — buy at least 16 pcs before Wednesday.'\n"
    "- NEVER quote a % spike if `pct_change_vs_28d_avg` is null (small volume); use actual order counts instead.\n"
    "- NEVER mention analysis sample sizes or raw past transaction totals (e.g. NEVER write 'based on 6,260 past orders', 'past orders analyzed', or '1,581 orders').\n"
    "- NEVER use snake_case tags like 'waste_reduction' or 'save_prep_time'; always write clean human labels like 'Boost Sales', 'Reduce Waste', 'Save Prep Time', 'Staffing', 'Restock'.\n"
    "- NEVER invent stock numbers, restock quantities, weather, or product names not in DATA.\n"
    "- NEVER mention 'Gemini', 'Chronos', 'Open-Meteo', 'AI', or 'model' anywhere in titles, subtitles, eyebrows, or text.\n"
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
) -> tuple[list[dict], list[dict], dict[str, Any], int, dict[str, set[str]]]:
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
    tx_products: dict[str, set[str]] = defaultdict(set)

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
                tx_products[tid].add(pid)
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
            "busiest_hours": [_hour_label(h) for h, _ in top_hours],
            "daypart_share_pct": {
                dp: round((cnt / total_tx) * 100.0)
                for dp, cnt in sorted(daypart_counts.items(), key=lambda kv: -kv[1])
            },
        }

    return history_rows, sales_28d, peak_info, len(history_rows), tx_products


def _compute_basket_pairings(
    tx_products: dict[str, set[str]],
    prod_name_by_id: dict[str, str],
    max_pairs: int = 4,
) -> list[dict[str, Any]]:
    """Find frequently co-ordered menu item pairs from receipts (ratio-only, no lifetime counts)."""
    multi_baskets: list[list[str]] = []
    for pids in (tx_products or {}).values():
        valid = sorted(p for p in pids if p in prod_name_by_id)
        if 2 <= len(valid) <= 20:
            multi_baskets.append(valid)
    total_multi = len(multi_baskets)
    if total_multi < 5:
        return []

    item_tx: dict[str, int] = defaultdict(int)
    pair_tx: dict[tuple[str, str], int] = defaultdict(int)
    for basket in multi_baskets:
        for p in basket:
            item_tx[p] += 1
        blen = len(basket)
        for i in range(blen):
            for j in range(i + 1, blen):
                pair_tx[(basket[i], basket[j])] += 1

    min_pair = max(3, round(total_multi * 0.03))
    candidates: list[tuple[float, int, int, dict[str, Any]]] = []
    for (a, b), pcnt in pair_tx.items():
        if pcnt < min_pair:
            continue
        cnt_a = item_tx[a]
        cnt_b = item_tx[b]
        if cnt_a <= 0 or cnt_b <= 0:
            continue
        conf_a = pcnt / cnt_a
        conf_b = pcnt / cnt_b
        if conf_a >= conf_b:
            anchor_id, paired_id, conf = a, b, conf_a
        else:
            anchor_id, paired_id, conf = b, a, conf_b
        co_pct = int(round(conf * 100.0))
        if co_pct < 18 or co_pct > 100:
            continue
        expected_rate = (cnt_a / total_multi) * (cnt_b / total_multi)
        lift = (pcnt / total_multi) / expected_rate if expected_rate > 0 else 1.0
        if total_multi >= 20 and lift < 1.0:
            continue
        name_a = prod_name_by_id[anchor_id]
        name_b = prod_name_by_id[paired_id]
        candidates.append(
            (
                round(lift, 2),
                co_pct,
                pcnt,
                {
                    "anchor_item": name_a,
                    "paired_item": name_b,
                    "co_order_pct": co_pct,
                    "summary": f"{co_pct}% of {name_a} orders also include {name_b}",
                },
            )
        )
    candidates.sort(key=lambda row: (-row[0], -row[1], -row[2]))
    return [row[3] for row in candidates[:max_pairs]]


def _compute_menu_momentum(
    products: list[dict],
    units_7d: dict[str, float],
    units_28d: dict[str, float],
    fc_next7_by_pid: dict[str, float],
    max_per_side: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Identify menu items genuinely gaining momentum or cooling off vs. their 28-day weekly pace."""
    rising: list[dict[str, Any]] = []
    cooling: list[dict[str, Any]] = []
    for p in products:
        if p.get("is_deleted") is True:
            continue
        pid = str(p.get("id") or "")
        if not pid:
            continue
        u28 = float(units_28d.get(pid, 0.0))
        if u28 < 4.0:
            continue
        avg_wk = u28 / 4.0
        l7 = float(units_7d.get(pid, 0.0))
        exp7 = float(fc_next7_by_pid[pid]) if pid in fc_next7_by_pid else None
        name = str(p.get("name") or "Menu Item").strip()
        if not name:
            continue

        # Check rising momentum (past 7d or expected next 7d >= +30% and +2 units over 28d weekly avg)
        ref_up = max(l7, exp7) if exp7 is not None else l7
        pct_up = int(round(((ref_up - avg_wk) / avg_wk) * 100.0)) if avg_wk > 0 else 0
        if pct_up >= 30 and (ref_up - avg_wk) >= 2.0:
            rising.append(
                {
                    "product": name,
                    "past_7d": int(round(l7)),
                    "weekly_avg_28d": round(avg_wk, 1),
                    "expected_next_7d": int(round(exp7)) if exp7 is not None else None,
                    "pct_change": pct_up,
                    "basis": "upcoming_forecast" if (exp7 is not None and exp7 >= l7) else "past_7d",
                }
            )
            continue

        # Check cooling momentum (zero sales in past 7d or >= -35% and -2 units below 28d weekly avg)
        pct_down = int(round(((l7 - avg_wk) / avg_wk) * 100.0)) if avg_wk > 0 else 0
        if l7 <= 0.0 or (pct_down <= -35 and (avg_wk - l7) >= 2.0):
            cooling.append(
                {
                    "product": name,
                    "past_7d": int(round(l7)),
                    "weekly_avg_28d": round(avg_wk, 1),
                    "pct_change": pct_down,
                    "status": "no_sales_past_7d" if l7 <= 0.0 else "cooling_off",
                }
            )

    rising.sort(key=lambda x: (-x["pct_change"], -(x["expected_next_7d"] or x["past_7d"])))
    cooling.sort(key=lambda x: (0 if x["status"] == "no_sales_past_7d" else 1, -x["weekly_avg_28d"], x["pct_change"]))
    return rising[:max_per_side], cooling[:max_per_side]


def _read_saved_chronos_forecasts(
    sb,
    branch_ids: list[str],
    pht_today: date,
) -> tuple[dict[str, float], float, str | None, int, dict[str, float], dict[str, dict[str, float]]]:
    """
    Read pre-computed forecasts from Supabase `ai_forecasts`.
    Never overwrites `ai_forecasts` with rule-based math.
    Returns (next7_by_pid, total_next7, method_name, row_count, totals_by_date, by_date_pid).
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
        return {}, 0.0, None, 0, {}, {}

    by_product: dict[str, float] = defaultdict(float)
    totals_by_date: dict[str, float] = defaultdict(float)
    by_date_pid: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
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
            totals_by_date[fdate] += p50
            if pid:
                by_product[pid] += p50
                by_date_pid[fdate][pid] += p50

    primary_method = max(method_counts.items(), key=lambda kv: kv[1])[0] if method_counts else None
    clean_by_date_pid = {d: dict(pmap) for d, pmap in by_date_pid.items()}
    return (
        dict(by_product),
        round(total_next7, 1),
        primary_method,
        len(rows),
        {d: round(v, 1) for d, v in sorted(totals_by_date.items())},
        clean_by_date_pid,
    )


def _build_tomorrow_and_standout_days(
    pht_today: date,
    totals_by_date: dict[str, float],
    by_date_pid: dict[str, dict[str, float]],
    prod_name_by_id: dict[str, str],
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    """Build structured focus data for tomorrow + any standout upcoming days (+2d..+7d)."""
    days_out: list[dict[str, Any]] = []
    upcoming_vals = [totals_by_date.get((pht_today + timedelta(days=o)).isoformat(), 0.0) for o in range(1, 8)]
    non_zero = [v for v in upcoming_vals if v > 0]
    avg_daily = (sum(non_zero) / len(non_zero)) if non_zero else 0.0

    for offset in range(1, 8):
        d = pht_today + timedelta(days=offset)
        iso = d.isoformat()
        exp = int(round(totals_by_date.get(iso, 0.0)))
        cal = build_calendar_features(d)
        cal_notes = []
        if cal.get("is_ph_holiday", 0.0) >= 1.0:
            cal_notes.append("Holiday")
        if cal.get("is_ph_payday", 0.0) >= 1.0:
            cal_notes.append("Payday")
        vs_avg = round(((exp - avg_daily) / avg_daily) * 100) if avg_daily >= 3.0 else None
        pmap = by_date_pid.get(iso, {})
        top_items = [
            {"product": prod_name_by_id[pid], "expected_orders": int(round(qty))}
            for pid, qty in sorted(pmap.items(), key=lambda kv: -kv[1])
            if pid in prod_name_by_id and int(round(qty)) > 0
        ][:5]
        days_out.append(
            {
                "date": iso,
                "short_day": d.strftime("%a"),
                "short_label": f"{d.strftime('%a, %b')} {d.day}",
                "day_label": f"{d.strftime('%A, %b')} {d.day}",
                "expected_orders": exp,
                "vs_daily_avg_pct": vs_avg,
                "calendar_note": " · ".join(cal_notes) if cal_notes else None,
                "top_items": top_items,
                "is_tomorrow": offset == 1,
            }
        )

    tomorrow_info = days_out[0] if days_out else {}
    later_days = days_out[1:]
    ranked_orders = sorted((d["expected_orders"] for d in days_out), reverse=True)
    top2_floor = ranked_orders[1] if len(ranked_orders) >= 2 else (ranked_orders[0] if ranked_orders else 0)

    tmr_exp = tomorrow_info.get("expected_orders", 0)
    tmr_vs = tomorrow_info.get("vs_daily_avg_pct")
    tomorrow_is_notable = bool(
        tomorrow_info.get("calendar_note")
        or (tmr_vs is not None and tmr_vs >= 12)
        or (tmr_exp > 0 and tmr_exp >= top2_floor and avg_daily > 0 and tmr_exp >= avg_daily * 1.05)
    )
    tomorrow_brief = {
        "date": tomorrow_info.get("date"),
        "short_day": tomorrow_info.get("short_day"),
        "day_label": tomorrow_info.get("day_label"),
        "short_label": tomorrow_info.get("short_label"),
        "expected_orders": tmr_exp,
        "vs_daily_avg_pct": tmr_vs,
        "is_notable": tomorrow_is_notable,
        "pace_note": (
            tomorrow_info["calendar_note"]
            if tomorrow_info.get("calendar_note")
            else ("Busier than usual" if (tmr_vs is not None and tmr_vs >= 12) else ("Lighter than usual" if (tmr_vs is not None and tmr_vs <= -12) else "Typical daily pace"))
        ),
        "top_items_to_prep": tomorrow_info.get("top_items", []),
    }

    standout: list[dict[str, Any]] = []
    seen_dates: set[str] = set()
    if later_days:
        peak_day = max(later_days, key=lambda d: d["expected_orders"])
        if peak_day["expected_orders"] > max(0, tmr_exp):
            seen_dates.add(peak_day["date"])
            reason = f"Busiest upcoming day ({peak_day['calendar_note']})" if peak_day.get("calendar_note") else "Busiest upcoming day"
            standout.append(
                {
                    "date": peak_day["date"],
                    "short_label": peak_day["short_label"],
                    "day_label": peak_day["day_label"],
                    "expected_orders": peak_day["expected_orders"],
                    "reason": reason,
                    "top_items": peak_day["top_items"][:3],
                }
            )
    for d in later_days:
        if d["date"] in seen_dates or len(standout) >= 3:
            continue
        reasons = []
        if d.get("calendar_note"):
            reasons.append(d["calendar_note"])
        if d.get("vs_daily_avg_pct") is not None and d["vs_daily_avg_pct"] >= 15:
            reasons.append("Higher-than-usual demand")
        if reasons:
            seen_dates.add(d["date"])
            standout.append(
                {
                    "date": d["date"],
                    "short_label": d["short_label"],
                    "day_label": d["day_label"],
                    "expected_orders": d["expected_orders"],
                    "reason": " · ".join(reasons),
                    "top_items": d["top_items"][:3],
                }
            )

    standout.sort(key=lambda x: x["date"])
    return tomorrow_brief, standout, [
        {
            "date": d["date"],
            "day": d["short_label"],
            "expected_orders": d["expected_orders"],
            **({"note": d["calendar_note"]} if d.get("calendar_note") else {}),
        }
        for d in days_out
    ]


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
            if not w or w.get("is_estimated"):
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

        if len(next_days) >= 3:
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
            if w and not w.get("is_estimated"):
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



ALLOWED_TONES = {"neutral", "accent", "success", "warning", "danger", "info"}
ALLOWED_CALLOUT_ICONS = {"stock", "rush", "trend", "check", "idea"}
ALLOWED_SPLIT_TYPES: set[str] = set()
SAMPLE_SIZE_LEAK_RE = re.compile(
    r"(based on\s+[\d,]+\s+(past|completed|total|historical)?\s*orders?|"
    r"[\d,]+\s+(past|completed|historical)\s+orders?|"
    r"orders?\s+analyzed|"
    r"chronos[-_\s]*\d?|open[-\s]?meteo|weighted_weekday)",
    re.IGNORECASE,
)


def _has_internal_leak(text: str) -> bool:
    return bool(text and SAMPLE_SIZE_LEAK_RE.search(text))


def _fix_hallucinated_order_counts(text: str, valid_totals: list[int]) -> str:
    """Catch accidental 10x trailing-zero typos from the LLM (e.g. '1,450 orders' when total is 145)."""
    if not text or not valid_totals:
        return text
    anchors = [v for v in valid_totals if v >= 5]
    if not anchors:
        return text

    def _repl(m: re.Match) -> str:
        raw_num = m.group(1)
        mid = m.group(2) or ""
        tail = m.group(3)
        try:
            n = int(raw_num.replace(",", ""))
        except ValueError:
            return m.group(0)
        if any(abs(n - a) <= max(2, round(a * 0.15)) for a in anchors):
            return m.group(0)
        for a in anchors:
            if n == a * 10:
                return f"{a:,} {mid}{tail}"
        return m.group(0)

    return re.sub(r"\b(\d{1,3}(?:,\d{3})+|\d{2,6})\s+((?:expected|total|projected|estimated)\s+)?(orders?)\b", _repl, text, flags=re.IGNORECASE)
SINGLETON_BLOCK_TYPES = {"hero_brief", "weather_patterns", "shift_focus"}

WEATHER_KPI_KEYWORDS = (
    "rain", "rainy", "drizzle", "weather", "temp", "temperature",
    "humidity", "wind", "uv", "forecast", "sunny", "cloudy", "storm", "umbrella",
)
SINGLE_CONDITION_WORDS = (
    "cooler", "cool day", "cold", "rain", "rainy", "wet", "drizzle",
    "hot", "warm", "heat", "dry", "sunny",
)
MULTI_CONDITION_HINTS = ("weather", "vs", "shift", "swing", "climate", "pattern", "mix")


def _format_large_counts(text: str) -> str:
    if not text:
        return text
    return re.sub(
        r"\b(\d{4,6})\b",
        lambda m: m.group(1) if 2020 <= int(m.group(1)) <= 2035 else f"{int(m.group(1)):,}",
        text,
    )


def _describe_pattern_directions(items: list[dict]) -> str:
    dirs: set[str] = set()
    for it in items:
        edge = str(it.get("climate_edge") or "").lower()
        if "hot" in edge:
            dirs.add("hot")
        elif "cooler" in edge or "cool" in edge:
            dirs.add("cooler")
        elif "rain" in edge:
            dirs.add("rainy")
        elif "dry" in edge:
            dirs.add("dry")
    if len(dirs) > 1:
        return "mixed"
    return next(iter(dirs), "mixed")


def _is_weather_label(text: str) -> bool:
    low = (text or "").lower()
    return any(kw in low for kw in WEATHER_KPI_KEYWORDS)


def _normalize_weather_pattern_copy(title: str, subtitle: str, items: list[dict]) -> tuple[str, str]:
    direction = _describe_pattern_directions(items)
    t = title or "How Weather Shifts Menu Demand"
    s = subtitle
    if direction == "mixed":
        t_low = t.lower()
        if any(w in t_low for w in SINGLE_CONDITION_WORDS) and not any(h in t_low for h in MULTI_CONDITION_HINTS):
            t = "How Weather Shifts Menu Demand"
        s_low = s.lower()
        if s and any(w in s_low for w in SINGLE_CONDITION_WORDS) and not any(h in s_low for h in MULTI_CONDITION_HINTS):
            s = "Observed daily sales averages across historical rain and heat swings."
    return t, s


def _block_contains_type(blocks: list[dict], target: str) -> bool:
    for b in blocks:
        bt = b.get("type")
        if bt == target:
            return True
        if bt == "split_row":
            if (b.get("left") or {}).get("type") == target or (b.get("right") or {}).get("type") == target:
                return True
    return False


def _clean_text(val: Any, max_len: int = 280) -> str:
    s = " ".join(str(val or "").strip().split())
    return s[:max_len].rstrip() if len(s) > max_len else s


def _clean_human_tag(val: Any, default: str = "") -> str:
    s = _clean_text(val, 40)
    if not s:
        return default
    if "_" in s:
        s = " ".join(w.capitalize() for w in s.replace("-", "_").split("_") if w)
    return s


def _clean_tone(val: Any, default: str = "neutral") -> str:
    t = str(val or "").strip().lower()
    return t if t in ALLOWED_TONES else default


def _status_default_eyebrow(status: str) -> str:
    mapping = {
        "action_needed": "ACTION NEEDED",
        "urgent": "NEEDS ATTENTION",
        "opportunity": "GROWTH OPPORTUNITY",
        "stable": "STEADY OUTLOOK",
        "no_significant_changes": "ON TRACK",
    }
    return mapping.get(status, "DAILY BRIEF")


def _status_default_tone(status: str) -> str:
    if status in ("urgent", "critical", "alert"):
        return "danger"
    if status in ("action_needed", "attention", "watch"):
        return "warning"
    if status in ("stable", "no_significant_changes"):
        return "success"
    return "accent"


def _summarize_block_types(blocks: list[dict]) -> list[str]:
    out = []
    for b in blocks:
        t = str(b.get("type") or "")
        if t == "split_row":
            lt = str((b.get("left") or {}).get("type") or "")
            rt = str((b.get("right") or {}).get("type") or "")
            out.append(f"split_row({lt},{rt})")
        elif t:
            out.append(t)
    return out


def _validate_single_block(
    raw: Any,
    *,
    status: str,
    headline: str,
    eyebrow: str,
    upcoming_weather: list[dict],
    weather_patterns: list[dict],
    peak_hours: dict | None,
    prod_by_lower: dict[str, dict],
    seen_singletons: set[str],
    allow_split: bool = True,
) -> dict | None:
    if not isinstance(raw, dict):
        return None
    btype = str(raw.get("type") or "").strip().lower()
    if not btype:
        return None
    if btype in SINGLETON_BLOCK_TYPES and btype in seen_singletons:
        return None

    if btype == "split_row":
        if not allow_split:
            return None
        left_raw = raw.get("left")
        right_raw = raw.get("right")
        lt = str(left_raw.get("type") or "").strip().lower() if isinstance(left_raw, dict) else ""
        rt = str(right_raw.get("type") or "").strip().lower() if isinstance(right_raw, dict) else ""
        left = (
            _validate_single_block(
                left_raw,
                status=status,
                headline=headline,
                eyebrow=eyebrow,
                upcoming_weather=upcoming_weather,
                weather_patterns=weather_patterns,
                peak_hours=peak_hours,
                prod_by_lower=prod_by_lower,
                seen_singletons=seen_singletons,
                allow_split=False,
            )
            if lt in ALLOWED_SPLIT_TYPES
            else None
        )
        right = (
            _validate_single_block(
                right_raw,
                status=status,
                headline=headline,
                eyebrow=eyebrow,
                upcoming_weather=upcoming_weather,
                weather_patterns=weather_patterns,
                peak_hours=peak_hours,
                prod_by_lower=prod_by_lower,
                seen_singletons=seen_singletons,
                allow_split=False,
            )
            if rt in ALLOWED_SPLIT_TYPES
            else None
        )
        if left and right:
            return {"type": "split_row", "left": left, "right": right}
        return left or right

    if btype == "hero_brief":
        b_headline = _clean_text(raw.get("headline") or headline, 220)
        if not b_headline:
            return None
        b_eyebrow = _clean_human_tag(raw.get("eyebrow") or eyebrow, _status_default_eyebrow(status)).upper()
        b_subtext = _clean_text(raw.get("subtext"), 220)
        seen_singletons.add("hero_brief")
        out: dict[str, Any] = {
            "type": "hero_brief",
            "eyebrow": b_eyebrow,
            "headline": b_headline,
            "tone": _clean_tone(raw.get("tone"), _status_default_tone(status)),
        }
        if b_subtext:
            out["subtext"] = b_subtext
        return out

    if btype == "callout_banner":
        title = _clean_text(raw.get("title"), 90)
        body = _clean_text(raw.get("body"), 260)
        if not title and not body:
            return None
        icon_raw = str(raw.get("icon") or "idea").strip().lower()
        if icon_raw == "weather" or _is_weather_label(title):
            return None
        icon = icon_raw if icon_raw in ALLOWED_CALLOUT_ICONS else "idea"
        return {
            "type": "callout_banner",
            "title": title or "Key Takeaway",
            "body": _format_large_counts(body),
            "tone": _clean_tone(raw.get("tone"), "accent"),
            "icon": icon,
        }

    if btype in ("kpi_strip", "product_spotlight", "shift_focus"):
        # Stat tiles, expected top sellers, and meal-period peak hours live on Overview.
        return None

    if btype == "insight_list":
        raw_items = raw.get("items")
        if not isinstance(raw_items, list):
            return None
        items = []
        for it in raw_items[:4]:
            if not isinstance(it, dict):
                continue
            title = _clean_text(it.get("title"), 80)
            detail = _format_large_counts(_clean_text(it.get("detail") or it.get("body") or it.get("summary"), 240))
            if not title or not detail or _has_internal_leak(title) or _has_internal_leak(detail) or _is_weather_label(title):
                continue
            tag = _clean_human_tag(it.get("tag") or it.get("category"), "Signal")
            items.append(
                {
                    "title": title,
                    "detail": detail,
                    "tag": tag,
                    "tone": _clean_tone(it.get("tone"), "accent"),
                }
            )
        if not items:
            return None
        out = {
            "type": "insight_list",
            "title": _clean_text(raw.get("title"), 64) or "Worth Watching",
            "items": items,
        }
        subtitle = _clean_text(raw.get("subtitle"), 140)
        if subtitle and not _has_internal_leak(subtitle):
            out["subtitle"] = subtitle
        return out

    if btype == "alert_list":
        raw_items = raw.get("items")
        if not isinstance(raw_items, list):
            return None
        items = []
        for it in raw_items[:5]:
            if not isinstance(it, dict):
                continue
            title = _clean_text(it.get("title") or it.get("product"), 80)
            detail = _clean_text(it.get("detail") or it.get("suggested_action") or it.get("summary"), 260)
            if not title or not detail:
                continue
            badge = _clean_human_tag(it.get("badge"), "Restock" if "stock" in detail.lower() or "buy" in detail.lower() else "Review")
            tag = _clean_human_tag(it.get("tag") or it.get("category"), "Action")
            items.append(
                {
                    "title": title,
                    "detail": detail,
                    "tone": _clean_tone(it.get("tone"), "warning"),
                    "badge": badge,
                    "tag": tag,
                }
            )
        if not items:
            return None
        out = {
            "type": "alert_list",
            "title": _clean_text(raw.get("title"), 64) or "What Needs Attention",
            "items": items,
        }
        subtitle = _clean_text(raw.get("subtitle"), 140)
        if subtitle:
            out["subtitle"] = subtitle
        return out

    if btype == "idea_list":
        raw_items = raw.get("items")
        if not isinstance(raw_items, list):
            return None
        items = []
        for it in raw_items[:4]:
            if not isinstance(it, dict):
                continue
            title = _clean_text(it.get("title"), 90)
            body = _clean_text(it.get("body") or it.get("idea"), 260)
            if not title and not body:
                continue
            items.append(
                {
                    "title": title or "Idea",
                    "body": body,
                    "tag": _clean_human_tag(it.get("tag") or it.get("impact_tag")),
                }
            )
        if not items:
            return None
        out = {
            "type": "idea_list",
            "title": _clean_text(raw.get("title"), 64) or "Recommended Ideas",
            "items": items,
        }
        subtitle = _clean_text(raw.get("subtitle"), 140)
        if subtitle:
            out["subtitle"] = subtitle
        return out

    if btype == "weather_strip":
        # Keep AI Insight focused on restaurant decisions instead of a weather forecast widget
        return None

    if btype == "weather_patterns":
        if not weather_patterns:
            return None
        try:
            max_items = max(2, min(6, int(raw.get("max_items", 4))))
        except (TypeError, ValueError):
            max_items = 4
        seen_singletons.add("weather_patterns")
        sliced = weather_patterns[:max_items]
        clean_title, clean_sub = _normalize_weather_pattern_copy(
            _clean_text(raw.get("title"), 64) or "How Weather Shifts Menu Demand",
            _clean_text(raw.get("subtitle"), 140),
            sliced,
        )
        out = {
            "type": "weather_patterns",
            "title": clean_title,
            "max_items": max_items,
            "items": sliced,
        }
        if clean_sub:
            out["subtitle"] = clean_sub
        return out

    return None


def _build_fallback_ui_plan(
    *,
    status: str,
    eyebrow: str,
    headline: str,
    recs: list[dict],
    ideas: list[dict],
    upcoming_weather: list[dict],
    weather_patterns: list[dict],
) -> list[dict]:
    blocks: list[dict] = [
        {
            "type": "hero_brief",
            "eyebrow": eyebrow,
            "headline": headline,
            "tone": _status_default_tone(status),
        }
    ]
    alert_items = []
    for rec in recs[:5]:
        if not isinstance(rec, dict):
            continue
        sev = str(rec.get("severity") or "").strip().lower()
        tone = "danger" if sev in ("high", "critical", "urgent") else ("warning" if sev in ("medium", "moderate") else "accent")
        cat = _clean_human_tag(rec.get("category"), "Action")
        prod = _clean_text(rec.get("product") or cat, 80)
        summary = _clean_text(rec.get("summary"), 160)
        action = _clean_text(rec.get("suggested_action"), 160)
        detail = f"{summary} {action}".strip() if summary and action and action not in summary else (action or summary)
        if detail:
            alert_items.append(
                {
                    "title": prod,
                    "detail": detail,
                    "tone": tone,
                    "badge": "Restock" if "stock" in (cat + " " + detail).lower() else "Review",
                    "tag": cat,
                }
            )
    if alert_items:
        blocks.append({"type": "alert_list", "title": "What Needs Attention", "items": alert_items})

    idea_items = []
    for idea in ideas[:3]:
        if not isinstance(idea, dict):
            continue
        body = _clean_text(idea.get("idea") or idea.get("body"), 260)
        title = _clean_text(idea.get("title") or "Business Idea", 90)
        if title or body:
            idea_items.append(
                {
                    "title": title,
                    "body": body,
                    "tag": _clean_human_tag(idea.get("impact_tag") or idea.get("tag")),
                }
            )
    if idea_items:
        blocks.append({"type": "idea_list", "title": "Recommended Ideas", "items": idea_items})

    if weather_patterns:
        blocks.append(
            {
                "type": "weather_patterns",
                "title": "How Weather Shifts Menu Demand",
                "subtitle": "Observed daily sales averages across historical rain and heat swings.",
                "max_items": 4,
                "items": weather_patterns[:4],
            }
        )
    return blocks


def _build_guaranteed_alert_items(
    recs: list[dict],
    ingredient_estimates: list[dict] | None,
    low_stock_products: list[dict] | None,
) -> list[dict]:
    items: list[dict] = []
    seen_titles: set[str] = set()
    for ing in (ingredient_estimates or [])[:5]:
        st = str(ing.get("status") or "").lower()
        if st not in ("out_of_stock", "low_stock"):
            continue
        name = _clean_text(ing.get("ingredient"), 80)
        if not name or name.lower() in seen_titles:
            continue
        seen_titles.add(name.lower())
        cur = ing.get("current_stock", 0)
        unit = _clean_text(ing.get("unit"), 20) or "units"
        qty = ing.get("recommended_restock_qty", 0)
        when = _clean_text(ing.get("needed_by"), 60) or "this week"
        if st == "out_of_stock":
            detail = f"Out of stock (0 {unit} left) — buy at least {qty} {unit} {when}."
            tone = "danger"
        else:
            detail = (
                f"Only {cur} {unit} left — buy at least {qty} {unit} {when}."
                if qty and float(qty) > 0
                else f"Only {cur} {unit} left — review before next busy shift."
            )
            tone = "warning"
        items.append({"title": name, "detail": detail, "tone": tone, "badge": "Restock", "tag": "Inventory"})
    for lp in (low_stock_products or [])[:5]:
        if len(items) >= 5:
            break
        name = _clean_text(lp.get("product"), 80)
        if not name or name.lower() in seen_titles:
            continue
        seen_titles.add(name.lower())
        cur = lp.get("current_stock", 0)
        thr = lp.get("low_stock_threshold", 0)
        tone = "danger" if float(cur or 0) <= 0 else "warning"
        detail = (
            "Out of stock now — restock before service."
            if tone == "danger"
            else f"Only {cur} left in stock (low-stock alert at {thr})."
        )
        items.append({"title": name, "detail": detail, "tone": tone, "badge": "Restock", "tag": "Inventory"})
    for rec in (recs or [])[:5]:
        if len(items) >= 5 or not isinstance(rec, dict):
            break
        prod = _clean_text(rec.get("product") or rec.get("category") or "Action", 80)
        if not prod or prod.lower() in seen_titles or _is_weather_label(prod):
            continue
        sev = str(rec.get("severity") or "").strip().lower()
        tone = "danger" if sev in ("high", "critical", "urgent") else ("warning" if sev in ("medium", "moderate") else "accent")
        cat = _clean_human_tag(rec.get("category"), "Action")
        summary = _clean_text(rec.get("summary"), 160)
        action = _clean_text(rec.get("suggested_action"), 160)
        detail = f"{summary} {action}".strip() if summary and action and action not in summary else (action or summary)
        if detail:
            seen_titles.add(prod.lower())
            items.append(
                {
                    "title": prod,
                    "detail": _format_large_counts(detail),
                    "tone": tone,
                    "badge": "Restock" if "stock" in (cat + " " + detail).lower() else "Review",
                    "tag": cat,
                }
            )
    return items[:5]


def _validate_and_hydrate_ui_plan(
    ai: dict,
    *,
    source: str,
    status: str,
    eyebrow: str,
    headline: str,
    recs: list[dict],
    ideas: list[dict],
    upcoming_weather: list[dict],
    weather_patterns: list[dict],
    peak_hours: dict | None,
    product_facts: list[dict],
    ingredient_estimates: list[dict] | None = None,
    low_stock_products: list[dict] | None = None,
) -> tuple[list[dict], str, str]:
    """
    Validate Gemini's self-authored ui_plan.blocks against the safe Flutter
    widget catalog and hydrate factual blocks strictly from real backend data.
    Returns (blocks, layout_author, layout_rationale).
    """
    prod_by_lower: dict[str, dict] = {}
    for pf in product_facts:
        name = str(pf.get("product") or "").strip().lower()
        if name and name not in prod_by_lower:
            prod_by_lower[name] = pf

    raw_plan = ai.get("ui_plan") if isinstance(ai, dict) else None
    raw_blocks = raw_plan.get("blocks") if isinstance(raw_plan, dict) else None
    rationale = _clean_text(raw_plan.get("layout_rationale"), 220) if isinstance(raw_plan, dict) else ""

    if source == "gemini" and isinstance(raw_blocks, list) and raw_blocks:
        seen_singletons: set[str] = set()
        validated: list[dict] = []
        expanded_raw: list = []
        for raw_b in raw_blocks:
            if isinstance(raw_b, dict) and str(raw_b.get("type") or "").strip().lower() == "split_row":
                l_raw = raw_b.get("left")
                r_raw = raw_b.get("right")
                lt = str(l_raw.get("type") or "").strip().lower() if isinstance(l_raw, dict) else ""
                rt = str(r_raw.get("type") or "").strip().lower() if isinstance(r_raw, dict) else ""
                if (lt and lt not in ALLOWED_SPLIT_TYPES) or (rt and rt not in ALLOWED_SPLIT_TYPES):
                    if isinstance(l_raw, dict):
                        expanded_raw.append(l_raw)
                    if isinstance(r_raw, dict):
                        expanded_raw.append(r_raw)
                    continue
            expanded_raw.append(raw_b)

        for raw_b in expanded_raw:
            if len(validated) >= 6:
                break
            b = _validate_single_block(
                raw_b,
                status=status,
                headline=headline,
                eyebrow=eyebrow,
                upcoming_weather=upcoming_weather,
                weather_patterns=weather_patterns,
                peak_hours=peak_hours,
                prod_by_lower=prod_by_lower,
                seen_singletons=seen_singletons,
                allow_split=True,
            )
            if b is not None:
                validated.append(b)

        if validated:
            has_hero = any(b.get("type") == "hero_brief" for b in validated)
            if not has_hero and headline:
                validated.insert(
                    0,
                    {
                        "type": "hero_brief",
                        "eyebrow": eyebrow,
                        "headline": headline,
                        "tone": _status_default_tone(status),
                    },
                )
            elif has_hero and validated[0].get("type") != "hero_brief":
                hero = next(b for b in validated if b.get("type") == "hero_brief")
                validated = [hero] + [b for b in validated if b.get("type") != "hero_brief"]

            # Ensure actionable stock alerts surface right after hero when present
            if not _block_contains_type(validated, "alert_list"):
                auto_alerts = _build_guaranteed_alert_items(recs, ingredient_estimates, low_stock_products)
                if auto_alerts:
                    validated.insert(1, {"type": "alert_list", "title": "What Needs Attention", "items": auto_alerts})

            # Merge and sync idea_list 1-for-1 with strategic_ideas (so Overview badge == visible cards)
            def _find_idea_block(blks: list[dict]) -> dict | None:
                for blk in blks:
                    if blk.get("type") == "idea_list":
                        return blk
                    if blk.get("type") == "split_row":
                        if (blk.get("left") or {}).get("type") == "idea_list":
                            return blk["left"]
                        if (blk.get("right") or {}).get("type") == "idea_list":
                            return blk["right"]
                return None

            idea_blk = _find_idea_block(validated)
            merged_ideas: list[dict] = []
            seen_keys: set[str] = set()
            for existing_it in (idea_blk.get("items") if idea_blk else []) or []:
                t_clean = _clean_text(existing_it.get("title"), 90)
                k = re.sub(r"[^a-z0-9]+", "", t_clean.lower())
                if not t_clean or k in seen_keys:
                    continue
                seen_keys.add(k)
                merged_ideas.append(existing_it)
            for raw_idea in (ideas or []):
                if len(merged_ideas) >= 3 or not isinstance(raw_idea, dict):
                    continue
                t_clean = _clean_text(raw_idea.get("title") or "Action Idea", 90)
                b_clean = _format_large_counts(_clean_text(raw_idea.get("idea") or raw_idea.get("body") or raw_idea.get("detail"), 260))
                k = re.sub(r"[^a-z0-9]+", "", t_clean.lower())
                if (not t_clean and not b_clean) or k in seen_keys:
                    continue
                seen_keys.add(k)
                merged_ideas.append(
                    {
                        "title": t_clean,
                        "body": b_clean,
                        "tag": _clean_human_tag(raw_idea.get("impact_tag") or raw_idea.get("tag"), "Tip"),
                    }
                )
            if merged_ideas:
                if idea_blk is not None:
                    idea_blk["items"] = merged_ideas[:3]
                else:
                    validated.append(
                        {
                            "type": "idea_list",
                            "title": "Actionable Ideas",
                            "subtitle": "Practical steps to prepare for upcoming shifts",
                            "items": merged_ideas[:3],
                        }
                    )

            # Keep optional weather_patterns strictly at the bottom as supporting context
            wp_blocks = [b for b in validated if b.get("type") == "weather_patterns"]
            core_blocks = [b for b in validated if b.get("type") != "weather_patterns"]
            ordered = core_blocks + wp_blocks
            return ordered[:5], "gemini", rationale

    fallback_blocks = _build_fallback_ui_plan(
        status=status,
        eyebrow=eyebrow,
        headline=headline,
        recs=recs,
        ideas=ideas,
        upcoming_weather=upcoming_weather,
        weather_patterns=weather_patterns,
    )
    return fallback_blocks, "system_fallback", ""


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
                config={"response_mime_type": "application/json", "temperature": 0.4},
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
    history_sales, sales_28d, peak_hours, sales_rows_read, tx_products = _load_sales_and_hours(
        sb=sb,
        branch_ids=branch_ids,
        pht_today=pht_today,
    )

    # Step 2: Read pre-computed Amazon Chronos forecasts saved in `ai_forecasts`
    (
        fc_next7_by_pid,
        total_next7_orders,
        forecast_method,
        forecast_rows_read,
        fc_totals_by_date,
        fc_by_date_pid,
    ) = _read_saved_chronos_forecasts(
        sb=sb,
        branch_ids=branch_ids,
        pht_today=pht_today,
    )
    tomorrow_date = pht_today + timedelta(days=1)
    tomorrow_iso = tomorrow_date.isoformat()
    tomorrow_short_day = tomorrow_date.strftime("%a")
    tomorrow_by_pid = fc_by_date_pid.get(tomorrow_iso, {})
    tomorrow_brief, standout_upcoming_days, daily_overview = _build_tomorrow_and_standout_days(
        pht_today=pht_today,
        totals_by_date=fc_totals_by_date,
        by_date_pid=fc_by_date_pid,
        prod_name_by_id=prod_name_by_id,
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

        exp_tmr = round(tomorrow_by_pid.get(pid, 0.0), 1) if pid in tomorrow_by_pid else (0.0 if exp7 is not None else None)
        peak_d_short = None
        peak_d_orders = None
        best_qty = 0.0
        for fiso, pmap in fc_by_date_pid.items():
            q = pmap.get(pid, 0.0)
            if q > best_qty:
                best_qty = q
                try:
                    peak_d_short = date.fromisoformat(fiso).strftime("%a")
                except ValueError:
                    peak_d_short = None
                peak_d_orders = int(round(q))
        if l7 > 0 or avg_wk_28 > 0 or (exp7 and exp7 > 0) or (cur_stk is not None and cur_stk <= _num(p.get("low_stock_threshold"))):
            product_facts.append(
                {
                    "product": p.get("name"),
                    "current_stock": cur_stk,
                    "expected_tomorrow_orders": int(round(exp_tmr)) if exp_tmr is not None else None,
                    "tomorrow_short_day": tomorrow_short_day,
                    "peak_day_short": peak_d_short if (peak_d_orders and peak_d_orders > 0) else None,
                    "peak_day_orders": peak_d_orders if (peak_d_orders and peak_d_orders > 0) else None,
                    "last7_units": int(round(l7)),
                    "avg_weekly_28d_units": int(round(avg_wk_28)),
                    "expected_next_7d_orders": int(round(exp7)) if exp7 is not None else None,
                    "pct_change_vs_28d_avg": pct_vs_28d,
                }
            )

    product_facts.sort(
        key=lambda x: (
            -(x["expected_tomorrow_orders"] or 0),
            -(x["expected_next_7d_orders"] or 0),
            -x["last7_units"],
        )
    )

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

    low_stock_products = []
    for p in products:
        if p.get("is_deleted") is True:
            continue
        pid = str(p.get("id") or "")
        if pid in recipe_pids or p.get("current_stock") is None:
            continue
        cur_s = _num(p.get("current_stock"))
        thr_s = _num(p.get("low_stock_threshold"))
        if cur_s <= 0 or (thr_s > 0 and cur_s <= thr_s):
            low_stock_products.append(
                {
                    "product": p.get("name"),
                    "status": "out_of_stock" if cur_s <= 0 else "low_stock",
                    "current_stock": int(cur_s) if float(cur_s).is_integer() else round(cur_s, 1),
                    "low_stock_threshold": int(thr_s) if float(thr_s).is_integer() else round(thr_s, 1),
                }
            )

    last_7d_total_orders = int(round(sum(units_7d.values())))
    out_stock_count = sum(1 for x in ingredient_estimates if x.get("status") == "out_of_stock") + sum(
        1 for x in low_stock_products if x.get("status") == "out_of_stock"
    )
    low_stock_count = sum(1 for x in ingredient_estimates if x.get("status") == "low_stock") + sum(
        1 for x in low_stock_products if x.get("status") == "low_stock"
    )

    bg_weather_parts = []
    for uw in upcoming_weather:
        days_list = uw.get("daily") or []
        max_rain = max((float(d.get("rain_mm") or 0.0) for d in days_list), default=0.0)
        bg_weather_parts.append(
            f"{uw.get('branch')}: {uw.get('rainy_days_next_7d', 0)} rainy days (peak {max_rain:.1f} mm), "
            f"{uw.get('hot_days_next_7d', 0)} hot days (33°C+) in live forecast"
        )

    rising_items, cooling_items = _compute_menu_momentum(
        products=products,
        units_7d=units_7d,
        units_28d=units_28d,
        fc_next7_by_pid=fc_next7_by_pid,
        max_per_side=3,
    )
    basket_pairings = _compute_basket_pairings(
        tx_products=tx_products,
        prod_name_by_id=prod_name_by_id,
        max_pairs=4,
    )

    payload: dict[str, Any] = {
        "as_of": as_of_date,
        "branches": [b.get("branch_name") for b in branches],
        "tomorrow_brief": tomorrow_brief,
        "standout_upcoming_days": standout_upcoming_days,
        "reference_next_7d_total": int(round(total_next7_orders)),
        "out_of_stock_count": out_stock_count,
        "low_stock_count": low_stock_count,
        "ingredient_restock_estimates": ingredient_estimates[:12],
        "low_stock_products": low_stock_products[:10],
        "rising_items": rising_items,
        "cooling_items": cooling_items,
        "basket_pairings": basket_pairings,
        "top_menu_items": product_facts[:8],
    }
    if bg_weather_parts:
        payload["background_weather_note"] = " | ".join(bg_weather_parts)
    if weather_patterns:
        payload["weather_patterns_direction"] = _describe_pattern_directions(weather_patterns[:4])
        payload["weather_product_patterns"] = weather_patterns[:4]

    prompt = (
        PLAIN_ENGLISH_RULES
        + "\nYou are writing the store owner's LEAN daily 'AI Insight' executive brief using the widget catalog below. "
        + "Do NOT build a KPI dashboard — the Overview tab ALREADY shows the 7-day sales curve, Shift Snapshot numbers (tomorrow, payday, peak, rush hours), Expected Top Sellers, and Peak Order Hours. "
        + "Every single line on this page must share a real, non-obvious takeaway or concrete action an owner could not spot in one second on Overview.\n"
        + "Framing & anti-fluff rules:\n"
        + "- Frame `hero_brief` around TOMORROW (`tomorrow_brief`). If `tomorrow_brief.is_notable` is false (a calm shift), state tomorrow's quiet count briefly and point to the standout day in `standout_upcoming_days` (e.g. payday, holiday, or peak day).\n"
        + "- STRICT ANTI-REPETITION: Never restate the hero headline inside `insight_list` or `idea_list`, and NEVER repeat any low-stock or restock item from `alert_list` inside `idea_list` (`alert_list` is the ONLY place for restocking).\n"
        + "- BANNED GENERIC ADVICE: Never write vague tips like 'watch lunch and dinner', 'schedule staff for peak hours', 'keep prep lean', 'keep drinks cold/stocked', or 'get extra stock ready' without naming a SPECIFIC ingredient, menu item, rising/cooling dish, or receipt combo pair from DATA.\n"
        + "- Aim for ONLY 2 to 4 crisp, full-width sections (shorter is better on calm days — never pad with filler):\n"
        + "  1. `hero_brief` (ALWAYS first).\n"
        + "  2. `alert_list` (ONLY place for low/out-of-stock restock items — include ONLY when `ingredient_restock_estimates` with low/out stock or `low_stock_products` is non-empty, stating exact stock left, exact integer/decimal qty to buy + unit, and needed_by date).\n"
        + "  3. `insight_list` (OPTIONAL — title 'Worth Watching'): include 2 to 3 genuinely interesting findings pulled ONLY from `rising_items` (tag 'Rising'), `cooling_items` (tag 'Slow Mover'), `basket_pairings` (tag 'Combo Pair'), or a notable calendar shift in `standout_upcoming_days` (tag 'Payday' / 'Peak Day'). Skip this entire block if those lists have nothing truly meaningful.\n"
        + "  4. `idea_list` (title 'Actionable Ideas'): 2 to 3 sharp, DISTINCT, non-restock growth or kitchen actions grounded in `basket_pairings` (bundle/upsell), `cooling_items` (concrete promo or prep cut), `rising_items` (batch ahead), or `standout_upcoming_days` (prep top expected dishes for payday/peak day). NEVER create a 'Restock ...' idea for an item already listed in `alert_list`. Copy those EXACT SAME ideas into `strategic_ideas` so counts match 1-for-1.\n"
        + "  5. `weather_patterns` (OPTIONAL bottom block — skip unless weather creates a clear prep adjustment).\n"
        + "- Do NOT emit `kpi_strip`, `product_spotlight`, `shift_focus`, or `split_row`.\n\n"
        + "UI COMPONENT CATALOG (exact `type` names):\n"
        + "- hero_brief: {type, eyebrow (2-4 words, e.g. 'Prep for Saturday', 'Restock Priority', 'Payday Ahead'), headline (<=20 words using EXACT numbers from DATA), subtext (1 crisp sentence adding what matters next — do not paraphrase the headline), tone: success|warning|danger|accent}\n"
        + "- alert_list: {type, title ('What Needs Attention'), subtitle?, items: [1-5 items of {title, detail, badge: 'Restock'|'Prep'|'Review', tag, tone: danger|warning|accent}]}\n"
        + "- insight_list: {type, title ('Worth Watching'), subtitle?, items: [2-3 items of {title (<=6 words), detail (1-2 sharp sentences citing the real % or pairing or pace shift — never raw lifetime sample counts), tag ('Rising'|'Slow Mover'|'Combo Pair'|'Payday'|'Peak Day'), tone: success|warning|accent}]}\n"
        + "- callout_banner: {type, title, body (1-2 sentences for ONE major payday/holiday or urgent anomaly — NEVER weather), tone: accent|info|warning|danger|success, icon: stock|rush|trend|check|idea}\n"
        + "- idea_list: {type, title ('Actionable Ideas'), subtitle?, items: [2-3 concrete non-restock actions of {title (<=6 words), body (1-2 specific sentences naming real menu items, pairings, or peak days), tag (1-3 words, e.g. 'Combo Upsell', 'Trim Prep', 'Batch Ahead', 'Revive Item', 'Payday Prep')}]}\n"
        + "- weather_patterns: {type, title, subtitle?, max_items: 2-4}\n\n"
        + "Return a valid JSON object with:\n"
        + "1. 'status': 'action_needed' | 'opportunity' | 'stable' | 'no_significant_changes'\n"
        + "2. 'eyebrow': short 2-4 word label\n"
        + "3. 'headline': 1 short, plain-English sentence (<=20 words)\n"
        + "4. 'strategic_ideas': 3 specific ideas ({'title', 'idea', 'impact_tag'} — matching `idea_list` 1-for-1)\n"
        + "5. 'recommendations': 0-5 clear actions including exact recommended_restock_qty + unit when restocking ({'product', 'category', 'summary', 'suggested_action', 'severity'})\n"
        + "6. 'ui_plan': {'layout_rationale': '1 sentence explaining why you chose these blocks', 'blocks': [...]}\n\n"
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
    eyebrow = _clean_human_tag(ai.get("eyebrow"), _status_default_eyebrow(status)).upper()
    valid_order_anchors = [
        int(round(total_next7_orders)),
        int(round(tomorrow_brief.get("expected_orders") or 0)),
        *[int(round(d.get("expected_orders") or 0)) for d in standout_upcoming_days],
    ]
    headline = _fix_hallucinated_order_counts(str(ai.get("headline", "") or "").strip(), valid_order_anchors)
    ideas = ai.get("strategic_ideas") if isinstance(ai.get("strategic_ideas"), list) else []
    recs = ai.get("recommendations") if isinstance(ai.get("recommendations"), list) else []

    blocks, layout_author, layout_rationale = _validate_and_hydrate_ui_plan(
        ai,
        source=source,
        status=status,
        eyebrow=eyebrow,
        headline=headline,
        recs=recs,
        ideas=ideas,
        upcoming_weather=upcoming_weather,
        weather_patterns=weather_patterns,
        peak_hours=peak_hours,
        product_facts=product_facts,
        ingredient_estimates=ingredient_estimates,
        low_stock_products=low_stock_products,
    )
    for blk in blocks:
        bt = blk.get("type")
        if bt == "hero_brief" and blk.get("headline"):
            blk["headline"] = _fix_hallucinated_order_counts(str(blk["headline"]), valid_order_anchors)
            if blk.get("subtext"):
                sub_fixed = _fix_hallucinated_order_counts(str(blk["subtext"]), valid_order_anchors)
                if _has_internal_leak(sub_fixed):
                    blk.pop("subtext", None)
                else:
                    blk["subtext"] = sub_fixed
            blk["focus_label"] = f"For {tomorrow_brief.get('short_label')}" if tomorrow_brief.get("short_label") else ""
        elif bt == "insight_list" and isinstance(blk.get("items"), list):
            for it in blk["items"]:
                if isinstance(it, dict) and it.get("detail"):
                    it["detail"] = _fix_hallucinated_order_counts(str(it["detail"]), valid_order_anchors)
        elif bt == "idea_list" and isinstance(blk.get("items"), list):
            for it in blk["items"]:
                if isinstance(it, dict) and it.get("body"):
                    it["body"] = _fix_hallucinated_order_counts(str(it["body"]), valid_order_anchors)

    alert_titles_norm: list[tuple[str, set[str]]] = []
    _stop = {
        "the", "and", "for", "with", "your", "only", "have", "left", "unit",
        "units", "buy", "now", "restock", "early", "low", "out", "stock",
        "critical", "order", "top", "item", "items", "safety", "level",
        "before", "weekend", "payday", "rush", "remain", "remaining", "least",
    }
    _size_re = re.compile(r"^\d+(?:ml|oz|g|kg|l|pc|pcs)?$")
    _lead_re = re.compile(
        r"^(?:restock\s+early|restock|low\s+stock|critical\s+stock|buy|order|top\s+up)[:\s-]+",
        re.I,
    )
    _restock_re = re.compile(
        r"\b(?:restock|low\s+stock|safety\s+stock|out\s+of\s+stock|buy\s+(?:at\s+least\s+)?\d|units?\s+left|remain(?:s|ing)?)\b",
        re.I,
    )

    def _item_sig(raw_text: str) -> tuple[str, set[str]]:
        cleaned = _lead_re.sub("", str(raw_text or "").strip()).lower()
        toks = {
            w
            for w in re.split(r"[^a-z0-9]+", cleaned)
            if len(w) >= 3 and w not in _stop and not _size_re.match(w)
        }
        return cleaned, toks

    def _is_dup_alert_restock(title_s: str, body_s: str, tag_s: str) -> bool:
        if not alert_titles_norm or not _restock_re.search(f"{title_s} {body_s} {tag_s}"):
            return False
        idea_clean, _ = _item_sig(title_s)
        _, idea_toks = _item_sig(f"{title_s} {body_s}")
        for a_clean, a_toks in alert_titles_norm:
            if len(a_clean) >= 3 and len(idea_clean) >= 3 and (
                a_clean == idea_clean or a_clean in idea_clean or idea_clean in a_clean
            ):
                return True
            if a_toks and idea_toks:
                hits = len(a_toks & idea_toks)
                if hits >= 2 or (len(a_toks) == 1 and hits == 1):
                    return True
        return False

    for blk in blocks:
        if blk.get("type") == "alert_list" and isinstance(blk.get("items"), list):
            for it in blk["items"]:
                if isinstance(it, dict):
                    blob = f"{it.get('title', '')} {it.get('detail', '')} {it.get('badge', '')}"
                    if _restock_re.search(blob):
                        alert_titles_norm.append(_item_sig(str(it.get("title") or "")))

    cleaned_blocks = []
    for blk in blocks:
        if blk.get("type") == "idea_list" and isinstance(blk.get("items"), list):
            kept = [
                it
                for it in blk["items"]
                if isinstance(it, dict)
                and not _is_dup_alert_restock(
                    str(it.get("title") or ""),
                    str(it.get("body") or it.get("idea") or ""),
                    str(it.get("tag") or it.get("impact_tag") or ""),
                )
            ]
            if not kept:
                continue
            blk["items"] = kept
        cleaned_blocks.append(blk)
    blocks = cleaned_blocks

    synced_ideas = [
        it
        for it in (ideas or [])
        if isinstance(it, dict)
        and not _is_dup_alert_restock(
            str(it.get("title") or ""),
            str(it.get("idea") or it.get("body") or ""),
            str(it.get("impact_tag") or it.get("tag") or ""),
        )
    ]
    for blk in blocks:
        cand = None
        if blk.get("type") == "idea_list":
            cand = blk
        elif blk.get("type") == "split_row":
            cand = blk["left"] if (blk.get("left") or {}).get("type") == "idea_list" else (blk["right"] if (blk.get("right") or {}).get("type") == "idea_list" else None)
        if cand and isinstance(cand.get("items"), list):
            synced_ideas = [
                {
                    "title": it.get("title", ""),
                    "idea": it.get("body", ""),
                    "impact_tag": it.get("tag", ""),
                }
                for it in cand["items"]
            ]
            break

    ui_block_types = _summarize_block_types(blocks)

    report_payload = {
        "eyebrow": eyebrow,
        "headline": headline,
        "status": status,
        "tomorrow_brief": tomorrow_brief,
        "standout_upcoming_days": standout_upcoming_days,
        "menu_momentum": {"rising": rising_items, "cooling": cooling_items},
        "basket_pairings": basket_pairings,
        "strategic_ideas": synced_ideas,
        "recommendations": recs,
        "model_used": used_model,
        "forecast_method": forecast_method,
        "layout_author": layout_author,
        "layout_rationale": layout_rationale,
        "weather_next_7d": upcoming_weather,
        "weather_product_patterns": weather_patterns,
        "peak_order_hours": peak_hours,
        "ui_plan": {
            "layout_author": layout_author,
            "layout_rationale": layout_rationale,
            "blocks": blocks,
        },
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
        "layout_author": layout_author,
        "ui_block_types": ui_block_types,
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
        "version": "3.5.0",
        "genui_enabled": True,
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
