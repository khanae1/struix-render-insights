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

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-2.5-flash").strip()
STRUIX_API_SECRET = os.getenv("STRUIX_API_SECRET", "").strip()

PHT_TZ = timezone(timedelta(hours=8))
CANCELLED_STATUSES = {"cancelled", "canceled", "void", "voided", "refunded"}
# Mon=0 .. Sun=6 restaurant demand multipliers
WEEKDAY_MULTIPLIERS = {
    0: 0.90,  # Mon
    1: 0.92,  # Tue
    2: 0.95,  # Wed
    3: 0.98,  # Thu
    4: 1.10,  # Fri
    5: 1.18,  # Sat
    6: 1.12,  # Sun
}

app = FastAPI(title="STRUIX Plain-English Insights API (Render)", version="2.3.0")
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
    "'depletion', 'optimize', 'optimization', 'mitigate', 'leverage', 'utilize', 'discrepancy', 'fluctuation', 'procurement', 'capitalize', 'units'.\n"
    "- ALWAYS use whole numbers for dish/order counts (e.g. '24 orders', NEVER '23.5 units').\n"
    "- For EVERY low-stock or out-of-stock ingredient, ALWAYS include ALL THREE details from DATA: "
    "(1) exact stock left (`current_stock` + `unit`), (2) exact amount to buy (`recommended_restock_qty` + `unit`), and (3) when it is needed (`needed_by`). "
    "Example: 'Only 4 pcs left — buy at least 16 pcs before Wednesday to cover this week.'\n"
    "- For EVERY waste alert, ALWAYS give a concrete kitchen action (e.g. '6 Blue Cheese burgers were thrown out — prep 2-3 fewer per shift and check storage times.').\n"
    "- NEVER quote a % spike if `pct_change_vs_28d_avg` is null (small volume); use actual order counts instead (e.g. 'sold 17 this week vs 6 normal').\n"
    "- NEVER use snake_case tags like 'waste_reduction' or 'save_labor'; always write clean human labels like 'Reduce Waste', 'Save Prep Time', 'Boost Sales'.\n"
    "- NEVER invent stock numbers, restock quantities, or product names not in DATA.\n"
    "- NEVER mention 'Gemini', 'AI', or 'model' in any title or label.\n"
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


def _num(val, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


def _parse_iso_to_pht_date(raw_ts: Any) -> date | None:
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
        return dt.astimezone(PHT_TZ).date()
    except Exception:
        try:
            return date.fromisoformat(s[:10])
        except Exception:
            return None


def _extract_tx_items(raw_items: Any) -> list[dict]:
    if raw_items is None:
        return []
    if isinstance(raw_items, str):
        try:
            raw_items = json.loads(raw_items)
        except Exception:
            return []
    if isinstance(raw_items, list):
        return [x for x in raw_items if isinstance(x, dict)]
    return []


def _batched(rows: list[dict], size: int = 400):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def _sync_daily_product_sales(
    sb,
    branch_ids: list[str],
    products: list[dict],
    pht_today: date,
    since_28d: date,
    now_utc: datetime,
) -> tuple[list[dict], int, str | None]:
    """
    Aggregates completed POS `transactions` from the past 28 days (PHT) into
    `ai_daily_product_sales` and returns the merged 28-day sales rows.
    """
    prod_name_by_id: dict[str, str] = {}
    prod_id_by_branch_name: dict[tuple[str, str], str] = {}
    for p in products:
        pid = str(p.get("id") or "").strip()
        bid = str(p.get("branch_id") or "").strip()
        pname = str(p.get("name") or "").strip()
        if pid:
            prod_name_by_id[pid] = pname or "Menu Item"
        if bid and pname and pid:
            prod_id_by_branch_name[(bid, pname.lower())] = pid

    # 1. Read existing ai_daily_product_sales rows (so any historical/seeded rows remain intact)
    existing_map: dict[tuple[str, str, str], dict] = {}
    try:
        existing_rows = (
            sb.table("ai_daily_product_sales")
            .select("branch_id, product_id, sale_date, units_sold")
            .in_("branch_id", branch_ids)
            .gte("sale_date", since_28d.isoformat())
            .lte("sale_date", pht_today.isoformat())
            .limit(10000)
            .execute()
            .data
            or []
        )
        for r in existing_rows:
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
    except Exception as exc:
        print(f"[STRUIX AI] Existing ai_daily_product_sales read warning: {exc}")

    # 2. Aggregate live completed transactions + transaction_items from the last 29 days UTC (covers full 28d PHT window)
    live_totals: dict[tuple[str, str, str], float] = defaultdict(float)
    since_utc_iso = (now_utc - timedelta(days=29)).isoformat()
    tx_meta: dict[str, tuple[str, str]] = {}

    try:
        offset = 0
        page_size = 1000
        while offset < 10000:
            batch = (
                sb.table("transactions")
                .select("id, branch_id, created_at, status")
                .in_("branch_id", branch_ids)
                .gte("created_at", since_utc_iso)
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
                if not tid or not bid:
                    continue
                sale_day = _parse_iso_to_pht_date(tx.get("created_at"))
                if sale_day is None or sale_day < since_28d or sale_day > pht_today:
                    continue
                tx_meta[tid] = (bid, sale_day.isoformat())
            if len(batch) < page_size:
                break
            offset += page_size

        tx_ids = list(tx_meta.keys())
        for i in range(0, len(tx_ids), 250):
            slice_ids = tx_ids[i:i + 250]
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
                if not meta:
                    continue
                bid, sdate = meta
                pid = str(item.get("product_id") or "").strip()
                if not pid:
                    continue
                qty = _num(item.get("quantity"), 1.0)
                if qty <= 0:
                    continue
                live_totals[(bid, pid, sdate)] += qty
    except Exception as exc:
        print(f"[STRUIX AI] Live transactions read warning: {exc}")

    # 3. Merge live transaction totals into ai_daily_product_sales rows to upsert
    rows_to_upsert: list[dict] = []
    for key, qty in live_totals.items():
        bid, pid, sdate = key
        row = {
            "branch_id": bid,
            "product_id": pid,
            "sale_date": sdate,
            "units_sold": round(qty, 2),
        }
        existing_map[key] = row
        rows_to_upsert.append(row)

    synced_count = 0
    sync_error = None
    if rows_to_upsert:
        try:
            for chunk in _batched(rows_to_upsert, 400):
                sb.table("ai_daily_product_sales").upsert(
                    chunk,
                    on_conflict="branch_id,product_id,sale_date",
                ).execute()
            synced_count = len(rows_to_upsert)
        except Exception as exc:
            # Fallback if unique constraint name differs: replace the touched date window
            try:
                touched_dates = sorted({r["sale_date"] for r in rows_to_upsert})
                sb.table("ai_daily_product_sales").delete().in_("branch_id", branch_ids).gte(
                    "sale_date", touched_dates[0]
                ).lte("sale_date", touched_dates[-1]).execute()
                for chunk in _batched(rows_to_upsert, 400):
                    sb.table("ai_daily_product_sales").insert(chunk).execute()
                synced_count = len(rows_to_upsert)
            except Exception as exc2:
                sync_error = f"{exc} | fallback: {exc2}"
                print(f"[STRUIX AI] Failed syncing ai_daily_product_sales: {sync_error}")

    return list(existing_map.values()), synced_count, sync_error


def _generate_and_save_forecasts(
    sb,
    branch_ids: list[str],
    products: list[dict],
    sales_28d: list[dict],
    pht_today: date,
    now_utc: datetime,
) -> tuple[int, float, str | None]:
    """
    Computes next-7-day (today .. today+7d) per-product demand forecasts using
    recency-weighted 7d/28d velocity + weekday seasonality and writes to `ai_forecasts`.
    """
    since_7d_iso = (pht_today - timedelta(days=6)).isoformat()

    # Aggregate 7d, 28d, and weekday averages per (branch_id, product_id)
    units_7d: dict[tuple[str, str], float] = defaultdict(float)
    units_28d: dict[tuple[str, str], float] = defaultdict(float)
    wd_totals: dict[tuple[str, str, int], float] = defaultdict(float)
    wd_days_seen: dict[int, set[str]] = defaultdict(set)

    for s in sales_28d:
        bid = str(s.get("branch_id") or "").strip()
        pid = str(s.get("product_id") or "").strip()
        sdate_str = str(s.get("sale_date") or "")[:10]
        if not bid or not pid or not sdate_str:
            continue
        u = _num(s.get("units_sold"))
        if u <= 0:
            continue
        key = (bid, pid)
        units_28d[key] += u
        if sdate_str >= since_7d_iso:
            units_7d[key] += u
        try:
            wd = date.fromisoformat(sdate_str).weekday()
            wd_totals[(bid, pid, wd)] += u
            wd_days_seen[wd].add(sdate_str)
        except Exception:
            pass

    active_prod_keys = set()
    for p in products:
        if p.get("is_deleted") is True:
            continue
        bid = str(p.get("branch_id") or "").strip()
        pid = str(p.get("id") or "").strip()
        if bid and pid:
            active_prod_keys.add((bid, pid))

    # Include any product that had sales in the last 28d (or active products with sales)
    candidate_keys = sorted(set(units_28d.keys()) | (active_prod_keys & set(units_7d.keys())))

    forecast_rows: list[dict] = []
    total_next7_p50 = 0.0
    gen_iso = now_utc.isoformat()

    for bid, pid in candidate_keys:
        u7 = units_7d.get((bid, pid), 0.0)
        u28 = units_28d.get((bid, pid), 0.0)
        avg7 = u7 / 7.0
        avg28 = u28 / 28.0
        base_daily = (0.65 * avg7) + (0.35 * avg28) if u7 > 0 else (0.85 * avg28)
        if base_daily <= 0.01:
            continue

        # Generate today (offset 0) through +7 days (offset 7)
        for offset in range(0, 8):
            fdate = pht_today + timedelta(days=offset)
            wd = fdate.weekday()
            default_mult = WEEKDAY_MULTIPLIERS.get(wd, 1.0)

            # Blend product's observed weekday ratio (if >=2 occurrences) with restaurant prior
            seen_cnt = max(1, len(wd_days_seen.get(wd, set())))
            if seen_cnt >= 2 and avg28 > 0:
                obs_wd_avg = wd_totals.get((bid, pid, wd), 0.0) / float(seen_cnt)
                obs_mult = max(0.6, min(1.5, obs_wd_avg / avg28))
                mult = (0.5 * obs_mult) + (0.5 * default_mult)
            else:
                mult = default_mult

            p50 = round(max(0.1, base_daily * mult), 2)
            p10 = round(max(0.0, p50 * 0.72), 2)
            p90 = round(p50 * 1.32, 2)

            if offset >= 1:
                total_next7_p50 += p50

            forecast_rows.append(
                {
                    "branch_id": bid,
                    "product_id": pid,
                    "forecast_date": fdate.isoformat(),
                    "units_p50": p50,
                    "units_p10": p10,
                    "units_p90": p90,
                    "method": "weighted_weekday_ma28",
                    "generated_at": gen_iso,
                }
            )

    if not forecast_rows:
        return 0, 0.0, None

    end_7d_iso = (pht_today + timedelta(days=7)).isoformat()
    today_iso = pht_today.isoformat()
    saved_count = 0
    forecast_error = None

    try:
        for chunk in _batched(forecast_rows, 400):
            sb.table("ai_forecasts").upsert(
                chunk,
                on_conflict="branch_id,product_id,forecast_date",
            ).execute()
        saved_count = len(forecast_rows)
    except Exception as exc:
        # Fallback 1: delete window + insert full columns
        try:
            sb.table("ai_forecasts").delete().in_("branch_id", branch_ids).gte(
                "forecast_date", today_iso
            ).lte("forecast_date", end_7d_iso).execute()
            for chunk in _batched(forecast_rows, 400):
                sb.table("ai_forecasts").insert(chunk).execute()
            saved_count = len(forecast_rows)
        except Exception as exc2:
            # Fallback 2: minimal required columns if p10/p90/generated_at differ
            try:
                minimal_rows = [
                    {
                        "branch_id": r["branch_id"],
                        "product_id": r["product_id"],
                        "forecast_date": r["forecast_date"],
                        "units_p50": r["units_p50"],
                        "method": r["method"],
                    }
                    for r in forecast_rows
                ]
                for chunk in _batched(minimal_rows, 400):
                    sb.table("ai_forecasts").upsert(
                        chunk,
                        on_conflict="branch_id,product_id,forecast_date",
                    ).execute()
                saved_count = len(minimal_rows)
            except Exception as exc3:
                forecast_error = f"{exc} | delete+insert: {exc2} | minimal: {exc3}"
                print(f"[STRUIX AI] Failed saving ai_forecasts: {forecast_error}")

    return saved_count, round(total_next7_p50, 1), forecast_error


def _build_fallback_ai_brief(
    product_facts: list[dict],
    ingredient_estimates: list[dict],
    total_next7_orders: float,
) -> dict:
    """Plain-English deterministic brief if Gemini API is unavailable."""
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
        headline = (
            f"{top['product']} led your menu with {int(round(top.get('last7_units', 0)))} orders "
            f"this week (~{int(round(total_next7_orders))} orders expected next 7 days)."
        )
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
                "idea": f"{top['product']} was your top seller with {int(round(top.get('last7_units', 0)))} orders in the past 7 days. Keep extra prep ready for Friday–Sunday rush.",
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
    for m in ("gemini-3.5-flash-lite", GEMINI_MODEL, GEMINI_FALLBACK_MODEL, "gemini-2.5-flash", "gemini-2.5-flash-lite"):
        if m and m not in candidates:
            candidates.append(m)

    client = genai.Client(api_key=GEMINI_API_KEY)
    last_err = None
    for model_name in candidates:
        try:
            resp = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config={"response_mime_type": "application/json"},
            )
            parsed = json.loads(resp.text)
            if isinstance(parsed, dict):
                return parsed, model_name, None
        except Exception as exc:
            last_err = f"{model_name}: {exc}"
            print(f"[STRUIX AI] Gemini call failed on {model_name}: {exc}")
            continue
    return None, None, last_err


def _run_company_insights(sb, company_id: str) -> dict:
    branches = (
        sb.table("branches")
        .select("id, branch_name, location, inventory_type")
        .eq("company_id", company_id)
        .eq("is_active", True)
        .execute()
        .data
        or []
    )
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
    since_28d = pht_today - timedelta(days=27)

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

    # Step 1: Sync live POS transactions -> ai_daily_product_sales (past 28d PHT)
    sales_28d, sales_rows_synced, sales_sync_error = _sync_daily_product_sales(
        sb=sb,
        branch_ids=branch_ids,
        products=products,
        pht_today=pht_today,
        since_28d=since_28d,
        now_utc=now_utc,
    )

    # Step 2: Generate & persist next-7-day demand forecasts -> ai_forecasts
    forecast_rows_saved, total_next7_orders, forecast_error = _generate_and_save_forecasts(
        sb=sb,
        branch_ids=branch_ids,
        products=products,
        sales_28d=sales_28d,
        pht_today=pht_today,
        now_utc=now_utc,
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

    # Aggregate 7-day and 28-day units per product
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

    # Product trends using 28-day weekly baseline (suppressing % spikes when baseline < 10/week)
    # In Advance Inventory branches, ignore products.current_stock for ALL non-Commercialized products!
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
        pct_vs_28d = round(((l7 - avg_wk_28) / avg_wk_28) * 100.0, 1) if avg_wk_28 >= 10.0 else None

        if l7 > 0 or avg_wk_28 > 0 or (cur_stk is not None and cur_stk <= _num(p.get("low_stock_threshold"))):
            product_facts.append(
                {
                    "product": p.get("name"),
                    "current_stock": cur_stk,
                    "last7_units": l7,
                    "avg_weekly_28d_units": avg_wk_28,
                    "pct_change_vs_28d_avg": pct_vs_28d,
                }
            )

    product_facts.sort(key=lambda x: -x["last7_units"])

    # Exact 7-day ingredient usage from recipes * max(last7, avg_weekly_28d)
    usage_7d_by_ing = defaultdict(float)
    for r in recipes:
        pid = str(r.get("product_id") or "")
        iid = str(r.get("ingredient_id") or "")
        qty_per_dish = _num(r.get("quantity"))
        if pid and iid and qty_per_dish > 0:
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

    # Build Flutter's exact `ui_plan.blocks` schema (`hero_brief`, `alert_list`, `idea_list`)
    out_cnt = sum(1 for x in ingredient_estimates if x.get("status") == "out_of_stock")
    low_cnt = sum(1 for x in ingredient_estimates if x.get("status") == "low_stock")
    top_prod = product_facts[0] if product_facts else None
    total_last7 = sum(x.get("last7_units", 0) for x in product_facts)

    hero_metrics = []
    if top_prod and top_prod.get("product"):
        hero_metrics.append(
            {
                "label": "Top Seller (7d)",
                "value": f"{top_prod['product']} ({int(round(top_prod.get('last7_units', 0)))} orders)",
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
        "sales_rows_synced": sales_rows_synced,
        "sales_sync_error": sales_sync_error,
        "forecast_rows_saved": forecast_rows_saved,
        "forecast_error": forecast_error,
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
        "version": "2.3.0",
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
