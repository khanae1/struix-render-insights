import json
import os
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

app = FastAPI(title="STRUIX Plain-English Insights API (Render)", version="2.0.0")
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
    "- Good example: '10 items are out of stock—restock Crispy Chicken Burger ingredients first, and prep less this week since orders may drop about 31%.'\n"
    "- Bad example: 'Prioritize immediate replenishment for critical low-stock items while addressing significant menu velocity shifts.'\n"
    "- Always name the actual dish or ingredient and give the real number from DATA.\n"
    "- NEVER invent numbers or item names not in DATA.\n"
    "- NEVER mention 'Gemini', 'AI', or 'model' in any title or label.\n"
)


class RunInsightsRequest(BaseModel):
    company_id: str


@app.get("/health")
def health():
    return {"ok": True, "service": "struix-insights-api"}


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

    ingredients = (
        sb.table("ingredients")
        .select("branch_id, name, stock_quantity, stock_unit, min_stock_level")
        .in_("branch_id", branch_ids)
        .execute()
        .data
        or []
    )
    products = (
        sb.table("products")
        .select("id, branch_id, name, stock, price")
        .in_("branch_id", branch_ids)
        .execute()
        .data
        or []
    )
    try:
        recent_sales = (
            sb.table("ai_daily_product_sales")
            .select("branch_id, product_name, sale_date, units_sold")
            .in_("branch_id", branch_ids)
            .gte("sale_date", since_7d)
            .execute()
            .data
            or []
        )
    except Exception:
        recent_sales = []

    low_stock = [
        {
            "name": i.get("name"),
            "stock": i.get("stock_quantity"),
            "unit": i.get("stock_unit"),
            "min": i.get("min_stock_level"),
        }
        for i in ingredients
        if (i.get("stock_quantity") or 0) <= max(float(i.get("min_stock_level") or 0), 0.0)
    ][:15]

    payload = {
        "as_of": datetime.now(timezone.utc).date().isoformat(),
        "branches": [b.get("branch_name") for b in branches],
        "low_or_out_of_stock_ingredients": low_stock,
        "total_products": len(products),
        "recent_7d_sales_sample": recent_sales[:40],
    }

    prompt = (
        PLAIN_ENGLISH_RULES
        + "\nReturn a valid JSON object with:\n"
        + "1. 'status': 'action_needed' | 'opportunity' | 'stable' | 'no_significant_changes'\n"
        + "2. 'headline': 1 short, plain-English sentence (<=22 words)\n"
        + "3. 'strategic_ideas': 0-3 simple, practical ideas ({'title', 'idea', 'impact_tag'})\n"
        + "4. 'recommendations': 0-5 clear actions ({'product', 'category', 'summary', 'suggested_action', 'severity'})\n\n"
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
