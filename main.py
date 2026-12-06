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

app = FastAPI(title="STRUIX Plain-English Insights API (Render)", version="2.1.0")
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
    "- NEVER use corporate or textbook jargon! BANNED words: 'replenishment', 'velocity', 'trajectory', 'optimize', "
    "'optimization', 'mitigate', 'leverage', 'utilize', 'discrepancy', 'fluctuation', 'procurement', 'capitalize'.\n"
    "- ALWAYS state the EXACT restock quantity and unit from DATA's `recommended_restock_qty` + `unit` whenever an item is low or out of stock "
    "(example: 'Order 12 kg Steamed Jasmine Rice, 8 kg Potato Fries, and 10 L Brewed Iced Tea Mix to cover the next 7 days.').\n"
    "- NEVER invent stock numbers, restock quantities, or product names not in DATA.\n"
    "- NEVER mention 'Gemini', 'AI', or 'model' in any title or label.\n"
)


class RunInsightsRequest(BaseModel):
    company_id: str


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
    since_7d = (datetime.now(timezone.utc) - timedelta(days=7)).date().isoformat()

    # 1) Fetch ingredients using actual schema columns (current_stock, low_stock_threshold, stock_unit)
    ingredients = (
        sb.table("ingredients")
        .select("id, branch_id, name, current_stock, stock_unit, low_stock_threshold")
        .in_("branch_id", branch_ids)
        .execute()
        .data
        or []
    )
    products = (
        sb.table("products")
        .select("id, branch_id, name, current_stock, price, product_type")
        .in_("branch_id", branch_ids)
        .execute()
        .data
        or []
    )
    prod_ids = [p["id"] for p in products if p.get("id")]

    # 2) Fetch 7-day sales & recipes so we can compute EXACT ingredient restock quantities
    try:
        recent_sales = (
            sb.table("ai_daily_product_sales")
            .select("branch_id, product_id, product_name, sale_date, units_sold")
            .in_("branch_id", branch_ids)
            .gte("sale_date", since_7d)
            .execute()
            .data
            or []
        )
    except Exception:
        recent_sales = []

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

    # Sum 7-day units sold per product_id
    units_7d_by_prod = defaultdict(float)
    for s in recent_sales:
        pid = s.get("product_id")
        if pid:
            units_7d_by_prod[pid] += _num(s.get("units_sold"))

    # Compute projected 7-day ingredient usage from recipes * product sales
    usage_7d_by_ing = defaultdict(float)
    for r in recipes:
        pid = r.get("product_id")
        iid = r.get("ingredient_id")
        qty_per_dish = _num(r.get("quantity"))
        if pid and iid and qty_per_dish > 0:
            usage_7d_by_ing[iid] += units_7d_by_prod.get(pid, 0.0) * qty_per_dish

    # Build exact restock estimate per ingredient
    ingredient_estimates = []
    for ing in ingredients:
        iid = ing.get("id")
        cur = _num(ing.get("current_stock"))
        low_thr = _num(ing.get("low_stock_threshold"))
        unit = (ing.get("stock_unit") or "units").strip()
        est_7d_need = usage_7d_by_ing.get(iid, 0.0)

        # Target 7-day stock = max(projected 7d usage + 25% buffer, 2 * low_stock_threshold)
        target_7d = max(est_7d_need * 1.25, low_thr * 2.0, low_thr + 1.0 if cur <= 0 else 0.0)
        restock_needed = max(0.0, target_7d - cur)
        # Round nicely to whole number or 0.5
        restock_needed = math.ceil(restock_needed * 2.0) / 2.0 if restock_needed > 0 else 0.0

        status = "out_of_stock" if cur <= 0 else ("low_stock" if (low_thr > 0 and cur <= low_thr) else "ok")
        if status != "ok" or restock_needed > 0:
            ingredient_estimates.append({
                "name": ing.get("name"),
                "status": status,
                "current_stock": cur,
                "low_stock_threshold": low_thr,
                "unit": unit,
                "projected_7d_usage": round(est_7d_need, 1),
                "recommended_restock_qty": int(restock_needed) if restock_needed.is_integer() else restock_needed,
            })

    # Sort out_of_stock first, then highest recommended_restock_qty
    ingredient_estimates.sort(key=lambda x: (0 if x["status"] == "out_of_stock" else 1, -x["recommended_restock_qty"]))

    payload = {
        "as_of": datetime.now(timezone.utc).date().isoformat(),
        "branches": [b.get("branch_name") for b in branches],
        "ingredient_restock_estimates": ingredient_estimates[:15],
        "total_products": len(products),
        "recent_7d_sales_sample": recent_sales[:40],
    }

    prompt = (
        PLAIN_ENGLISH_RULES
        + "\nReturn a valid JSON object with:\n"
        + "1. 'status': 'action_needed' | 'opportunity' | 'stable' | 'no_significant_changes'\n"
        + "2. 'headline': 1 short, plain-English sentence (<=22 words)\n"
        + "3. 'strategic_ideas': 0-3 simple, practical ideas ({'title', 'idea', 'impact_tag'})\n"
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

    record = {
        "company_id": body.company_id,
        "status": ai.get("status", "action_needed"),
        "headline": str(ai.get("headline", "")).strip(),
        "strategic_ideas": ai.get("strategic_ideas", []),
        "recommendations": ai.get("recommendations", []),
        "model_used": used_model,
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    try:
        sb.table("ai_business_insights").upsert(record, on_conflict="company_id").execute()
    except Exception:
        pass

    return record
