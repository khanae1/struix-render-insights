# STRUIX POS — Demand Forecasting & Daily AI Insights

Split-tier forecasting pipeline built for **STRUIX POS** so heavy foundation-model inference runs free on GitHub Actions while the Render Free Tier web service stays lightweight (<512 MB RAM).

## Architecture

1. **`forecast.py` (GitHub Actions, daily at 6:00 AM PHT / 22:00 UTC)**
   - Loads full historical sales per active branch (up to 730 days, ending yesterday PHT so today's partial count never depresses the curve) from Supabase `ai_daily_product_sales` merged with live completed `transactions` + `transaction_items`.
   - Fetches historical + 7-day forecast daily weather from **Open-Meteo** (`temperature_2m_max`, `temperature_2m_min`, `apparent_temperature_max`, `precipitation_sum`, `rain_sum`, `precipitation_hours`, `weather_code`) using each branch's pinned `latitude` and `longitude`.
   - Builds cyclical weekday/month features, Philippine payday markers (15th & month-end), fixed Philippine holidays, and climate flags (`is_rainy`, `is_heavy_rain`, `is_hot`).
   - Runs zero-shot covariate forecasting with **Amazon Chronos** (`amazon/chronos-3-mini` by default; `amazon/chronos-2` selectable from the workflow dropdown or `CHRONOS_MODEL_ID`) with cross-learning across sibling menu items.
   - Replaces each branch's `[today .. today+7d]` rows in Supabase `ai_forecasts` with `units_p10`, `units_p50`, and `units_p90` quantiles.

2. **`main.py` (Render FastAPI service)**
   - Reads the saved Chronos `ai_forecasts` rows (never overwrites them with rule-based math).
   - Computes observed rainy-vs-dry and hot-vs-mild product shifts across full branch history plus peak order hours from `transactions.created_at` (PHT).
   - Calls **Gemini** (`gemini-3.5-flash-lite` with `gemini-3.1-flash-lite` and `gemini-3.6-flash` fallback) to write the plain-English daily brief saved to `ai_analysis_reports`.

3. **`notebooks/struix_chronos_weather_forecasting.ipynb`**
   - Reproducible documentation notebook (Colab & local Jupyter ready) covering data extraction, hourly peak visualization, Open-Meteo stitching, climate-vs-product correlation charts, Chronos inference, and a 7-day holdout backtest (MAE, RMSE, WAPE) comparing **Chronos + Weather + Calendar** vs. **Chronos Calendar-Only** vs. **Seasonal Naive**.

## Required GitHub Actions Secrets

Add all four under **Settings → Secrets and variables → Actions**:
- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY`
- `RENDER_INSIGHTS_URL`
- `STRUIX_API_SECRET`

## Local Usage

```bash
# Dry-run Chronos forecaster locally without writing to Supabase
pip install -r requirements-forecast.txt
python forecast.py --dry-run

# Switch to Chronos-2
python forecast.py --model amazon/chronos-2 --dry-run

# Run Render insights API locally
pip install -r requirements.txt
uvicorn main:app --reload
```
