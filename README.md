# STRUIX Plain-English Insights API (`struix-render-insights`)

Slim Python FastAPI service for **Render** — handles ONLY `/api/insights/run` (called through your Cloudflare Edge Worker).
All fast edge APIs (Resend OTP, Google Places, and 5-minute Batch Restock Cron) run directly on your **Cloudflare Edge Worker** (`struix-edge-worker`).

## Deploy to Render
1. Push this folder to GitHub.
2. On Render: **New → Blueprint** → select repo (`render.yaml` auto-configures everything).
3. Add env vars: `SUPABASE_URL`, `SUPABASE_SERVICE_ROLE_KEY`, `GEMINI_API_KEY`, `STRUIX_API_SECRET`.
4. Copy your Render URL (e.g. `https://struix-insights-api.onrender.com`) into your Cloudflare Worker secret `RENDER_INSIGHTS_URL`.
