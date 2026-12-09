import json
import math
import os
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from supabase import create_client
from google import genai

load_dotenv()

SUPABASE_URL = os.getenv("SUPABASE_URL", "").strip()
SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip()
GEMINI_FALLBACK_MODEL = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.1-flash-lite").strip()
STRUIX_API_SECRET = os.getenv("STRUIX_API_SECRET", "").strip()

app = FastAPI(title="STRUIX Plain-English Insights API (Render)", version="2.2.0")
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
    if ru in ("ml", "milliliter", "milliliters", "millilitre", "millilitres") and su in ("l", "lt", "ltr", "liter", "liters", "litre", "litres"):
        return 1000.0
    if ru in ("mg",) and su in ("g", "gram", "grams"):
        return 1000.0
    if ru in ("mg",) and su in ("kg", "kilogram", "kilograms"):
        return 1000000.0
    return 1.0


def _num(val, default=0.0) -> float:
    try:
        if val is None:
            return default
        return float(val)
    except (TypeError, ValueError):
        return default


@app.get("/health")
def health():
    return {"ok": True, "service": "struix-insights-api", "model": GEMINI_MODEL}


@app.post("/api/insights/run")
def run_insights(
    body: RunInsightsRequest,
    x_struix_secret: str | None = Header(default=None),
):
    if STRUIX_API_SECRET and x_struix_secret != STRUIX_API_SECRET:
        raise HTTPException(status_code=401, detail="Unauthorized")
    if not SUPABASE_URL or not SUPABASE_SERVICE_ROLE_KEY:
        raise HTTPException(status_code=500, detail="Supabase env vars not configured")
    if not GEMINI_API_KEY:
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured")

    sb = create_client(SUPABASE_URL, SUPABASE_SERVICE_ROLE_KEY)
    branches = (
        sb.table("branches")
        .select("id, branch_name, location, inventory_type")
        .eq("company_id", body.company_id)
        .eq("is_active", True)
        .execute()
        .data
        or []
    )
    if not branches:
        return {"status": "no_branches", "company_id": body.company_id}

    branch_ids = [b["id"] for b in branches]
    adv_branch_ids = {
        str(b["id"])
        for b in branches
        if str(b.get("inventory_type") or "").strip().lower() == "advance"
    }
    now_utc = datetime.now(timezone.utc)
    since_7d = (now_utc - timedelta(days=7)).date().isoformat()
    since_28d = (now_utc - timedelta(days=28)).date().isoformat()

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
        .select("id, branch_id, name, current_stock, low_stock_threshold, price, product_type")
        .in_("branch_id", branch_ids)
        .execute()
        .data
        or []
    )
    prod_ids = [p["id"] for p in products if p.get("id")]

    try:
        sales_28d = (
            sb.table("ai_daily_product_sales")
            .select("branch_id, product_id, product_name, sale_date, units_sold")
            .in_("branch_id", branch_ids)
            .gte("sale_date", since_28d)
            .execute()
            .data
            or []
        )
    except Exception:
        sales_28d = []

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
        if str(s.get("sale_date") or "") >= since_7d:
            units_7d[pid] += u

    # Product trends using 28-day weekly baseline (suppressing % spikes when baseline < 10/week)
    # In Advance Inventory branches, ignore products.current_stock for ALL non-Commercialized products!
    product_facts = []
    for p in products:
        pid = str(p.get("id") or "")
        bid = str(p.get("branch_id") or "")
        ptype = str(p.get("product_type") or "").strip().lower()
        is_direct_stock = (bid not in adv_branch_ids) or (ptype in ("commercialized", "direct", "retail"))
        cur_stk = _num(p.get("current_stock")) if (is_direct_stock and pid not in recipe_pids and p.get("current_stock") is not None) else None

        l7 = round(units_7d.get(pid, 0.0), 1)
        avg_wk_28 = round(units_28d.get(pid, 0.0) / 4.0, 1)
        pct_vs_28d = round(((l7 - avg_wk_28) / avg_wk_28) * 100.0, 1) if avg_wk_28 >= 10.0 else None

        if l7 > 0 or avg_wk_28 > 0 or (cur_stk is not None and cur_stk <= _num(p.get("low_stock_threshold"))):
            product_facts.append({
                "product": p.get("name"),
                "current_stock": cur_stk,
                "last7_units": l7,
                "avg_weekly_28d_units": avg_wk_28,
                "pct_change_vs_28d_avg": pct_vs_28d,
            })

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
            runout_date = now_utc + timedelta(days=max(1, int(days_left)))
            if days_left <= 1.0:
                needed_by = "today or tomorrow morning"
            elif days_left <= 6.0:
                needed_by = f"before {runout_date.strftime('%A')} (~{max(1, round(days_left))} days left)"
            else:
                needed_by = "this week"
        else:
            days_left = None
            needed_by = "before next busy shift"

        status = "out_of_stock" if cur <= 0 else ("low_stock" if (low_thr > 0 and cur <= low_thr) else "ok")
        if status != "ok" or restock_needed > 0:
            ingredient_estimates.append({
                "ingredient": ing.get("name"),
                "status": status,
                "current_stock": int(cur) if float(cur).is_integer() else round(cur, 1),
                "low_stock_threshold": int(low_thr) if float(low_thr).is_integer() else round(low_thr, 1),
                "unit": unit,
                "expected_7d_need": round(est_7d_need, 1),
                "days_left": days_left,
                "needed_by": needed_by,
                "recommended_restock_qty": int(restock_needed) if restock_needed.is_integer() else restock_needed,
            })

    ingredient_estimates.sort(key=lambda x: (0 if x["status"] == "out_of_stock" else 1, -x["recommended_restock_qty"]))

    payload = {
        "as_of": now_utc.date().isoformat(),
        "branches": [b.get("branch_name") for b in branches],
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

    client = genai.Client(api_key=GEMINI_API_KEY)
    used_model = GEMINI_MODEL
    try:
        resp = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
    except Exception:
        used_model = GEMINI_FALLBACK_MODEL
        resp = client.models.generate_content(
            model=GEMINI_FALLBACK_MODEL,
            contents=prompt,
            config={"response_mime_type": "application/json"},
        )
    ai = json.loads(resp.text)

    pht_now = now_utc + timedelta(hours=8)
    as_of_date = pht_now.date().isoformat()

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
        hero_metrics.append({
            "label": "Top Seller (7d)",
            "value": f"{top_prod['product']} ({int(round(top_prod.get('last7_units', 0)))} orders)",
            "tone": "accent",
        })
    if total_last7 > 0:
        hero_metrics.append({
            "label": "Past 7 Days Volume",
            "value": f"{int(round(total_last7))} orders",
            "tone": "neutral",
        })
    hero_metrics.append({
        "label": "Stock Alerts",
        "value": f"{out_cnt} out · {low_cnt} low" if (out_cnt + low_cnt) > 0 else "All healthy",
        "tone": "danger" if out_cnt > 0 else ("warning" if low_cnt > 0 else "success"),
    })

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
        alert_items.append({
            "title": prod,
            "detail": detail,
            "tone": tone,
            "badge": "Restock" if "stock" in (cat + " " + detail).lower() else "Review",
            "tag": cat,
        })

    idea_items = []
    for idea in ideas[:3]:
        if not isinstance(idea, dict):
            continue
        idea_items.append({
            "title": str(idea.get("title") or "Business Idea").strip(),
            "body": str(idea.get("idea") or idea.get("body") or "").strip(),
            "tag": str(idea.get("impact_tag") or idea.get("tag") or "").strip(),
        })

    blocks = [
        {
            "type": "hero_brief",
            "eyebrow": "DAILY BUSINESS BRIEF",
            "headline": headline,
            "metrics": hero_metrics,
        }
    ]
    if alert_items:
        blocks.append({
            "type": "alert_list",
            "title": "What Needs Attention",
            "items": alert_items,
        })
    if idea_items:
        blocks.append({
            "type": "idea_list",
            "title": "Recommended Ideas",
            "items": idea_items,
        })

    report_payload = {
        "headline": headline,
        "status": status,
        "strategic_ideas": ideas,
        "recommendations": recs,
        "model_used": used_model,
        "ui_plan": {"blocks": blocks},
    }

    analysis_row = {
        "company_id": body.company_id,
        "as_of_date": as_of_date,
        "source": "gemini",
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
        "company_id": body.company_id,
        "as_of_date": as_of_date,
        "status": status,
        "headline": headline,
        "model_used": used_model,
        "saved_table": saved_table,
        "save_error": save_error,
        "generated_at": now_utc.isoformat(),
    }
