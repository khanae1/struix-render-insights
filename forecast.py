"""
STRUIX POS — Amazon Chronos Zero-Shot Demand Forecaster (Weather + Calendar Covariates)

Runs daily in GitHub Actions (CPU runner, 7 GB RAM) before triggering the Render
Gemini insights API so forecasts never OOM Render Free Tier (512 MB RAM).

Pipeline per active branch:
1. Reads full historical product sales (up to MAX_HISTORY_DAYS, default 730) from
   Supabase (`ai_daily_product_sales` merged with live completed `transactions` +
   `transaction_items`), ending at YESTERDAY (PHT) so today's partial 0-count
   never distorts the curve.
2. Fetches historical + 7-day forecast daily weather from Open-Meteo using each
   branch's stored `latitude` and `longitude` (gracefully degrades to calendar-only
   covariates if coordinates are not pinned yet).
3. Builds a continuous daily DataFrame (`context_df` + known `future_df`) with
   temperature, apparent temperature, rain/precipitation, rain hours, WMO code,
   climate flags, cyclical weekday/month features, Philippine paydays (15th/30th),
   and Philippine fixed holidays.
4. Forecasts `prediction_length = 8` steps (Today through Today + 7 days) using
   Amazon Chronos (`amazon/chronos-3-mini` by default, fallback `amazon/chronos-2`),
   generating probabilistic P10, P50, and P90 unit quantiles per menu item.
5. Atomically refreshes each branch's `[today .. today+7d]` window inside Supabase
   `ai_forecasts` (always preserving required `company_id`).
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

from weather_utils import (
    CALENDAR_COVARIATE_COLS,
    WEATHER_COVARIATE_COLS,
    build_calendar_features,
    fetch_branch_weather,
)

load_dotenv()

PHT_TZ = timezone(timedelta(hours=8))
CANCELLED_STATUSES = {"cancelled", "canceled", "void", "voided", "refunded"}
DEFAULT_MODEL_ID = "amazon/chronos-3-mini"
FALLBACK_MODEL_ID = "amazon/chronos-2"
MAX_HISTORY_DAYS = int(os.getenv("CHRONOS_MAX_HISTORY_DAYS", "730"))
MIN_CONTEXT_DAYS = int(os.getenv("CHRONOS_MIN_CONTEXT_DAYS", "7"))
HORIZON_DAYS = 8  # offset 0 (Today) .. offset 7 (Today + 7 days)


def _num(val: Any, default: float = 0.0) -> float:
    try:
        if val is None:
            return default
        f = float(val)
        return f if np.isfinite(f) else default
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


def _batched(rows: list[dict], size: int = 400):
    for i in range(0, len(rows), size):
        yield rows[i : i + size]


def _load_active_branches(sb, company_id: str | None = None) -> list[dict]:
    """Fetch active branches with geolocation metadata (tolerating optional timezone column)."""
    cols_attempts = [
        "id, company_id, branch_name, location, latitude, longitude, timezone, is_active",
        "id, company_id, branch_name, location, latitude, longitude, is_active",
    ]
    last_exc: Exception | None = None
    for cols in cols_attempts:
        try:
            q = sb.table("branches").select(cols).eq("is_active", True)
            if company_id:
                q = q.eq("company_id", company_id)
            return q.execute().data or []
        except Exception as exc:
            last_exc = exc
            continue
    raise RuntimeError(f"Failed loading branches from Supabase: {last_exc}")


def _load_branch_sales_history(
    sb,
    branch_id: str,
    min_date: date,
    context_end: date,
) -> tuple[dict[tuple[str, date], float], date | None]:
    """
    Merge historical `ai_daily_product_sales` with live completed `transactions` +
    `transaction_items` for a single branch across [min_date .. context_end].
    Returns ((product_id, sale_date) -> units_sold, earliest_sale_date).
    """
    sales_map: dict[tuple[str, date], float] = {}
    min_iso = min_date.isoformat()
    end_iso = context_end.isoformat()

    # 1. Existing daily aggregated sales view/table
    try:
        offset = 0
        page_size = 1000
        while offset < 100000:
            rows = (
                sb.table("ai_daily_product_sales")
                .select("product_id, sale_date, units_sold")
                .eq("branch_id", branch_id)
                .gte("sale_date", min_iso)
                .lte("sale_date", end_iso)
                .range(offset, offset + page_size - 1)
                .execute()
                .data
                or []
            )
            if not rows:
                break
            for r in rows:
                pid = str(r.get("product_id") or "").strip()
                sdate_str = str(r.get("sale_date") or "")[:10]
                if not pid or not sdate_str:
                    continue
                try:
                    sd = date.fromisoformat(sdate_str)
                except ValueError:
                    continue
                u = _num(r.get("units_sold"))
                if u > 0:
                    sales_map[(pid, sd)] = u
            if len(rows) < page_size:
                break
            offset += page_size
    except Exception as exc:
        print(f"[STRUIX Chronos] ai_daily_product_sales warning ({branch_id}): {exc}")

    # 2. Live completed transactions + transaction_items
    live_totals: dict[tuple[str, date], float] = defaultdict(float)
    min_utc_iso = (datetime.combine(min_date - timedelta(days=1), datetime.min.time(), tzinfo=timezone.utc)).isoformat()
    tx_dates: dict[str, date] = {}
    try:
        offset = 0
        page_size = 1000
        while offset < 100000:
            tx_rows = (
                sb.table("transactions")
                .select("id, created_at, status")
                .eq("branch_id", branch_id)
                .gte("created_at", min_utc_iso)
                .range(offset, offset + page_size - 1)
                .execute()
                .data
                or []
            )
            if not tx_rows:
                break
            for tx in tx_rows:
                st = str(tx.get("status") or "").strip().lower()
                if st in CANCELLED_STATUSES:
                    continue
                tid = str(tx.get("id") or "").strip()
                if not tid:
                    continue
                sd = _parse_iso_to_pht_date(tx.get("created_at"))
                if sd is None or sd < min_date or sd > context_end:
                    continue
                tx_dates[tid] = sd
            if len(tx_rows) < page_size:
                break
            offset += page_size

        tx_ids = list(tx_dates.keys())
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
                pid = str(item.get("product_id") or "").strip()
                sd = tx_dates.get(tid)
                if not pid or sd is None:
                    continue
                qty = _num(item.get("quantity"), 1.0)
                if qty > 0:
                    live_totals[(pid, sd)] += qty
    except Exception as exc:
        print(f"[STRUIX Chronos] Live transactions warning ({branch_id}): {exc}")

    # Overlay live totals (take max to avoid losing archived rows while keeping fresh POS edits)
    for key, qty in live_totals.items():
        sales_map[key] = max(sales_map.get(key, 0.0), round(qty, 4))

    if not sales_map:
        return {}, None

    earliest = min(sd for (_, sd) in sales_map.keys())
    return sales_map, earliest


def build_branch_dataframes(
    branch_id: str,
    product_ids: list[str],
    sales_map: dict[tuple[str, date], float],
    start_date: date,
    context_end: date,
    forecast_start: date,
    horizon_days: int,
    weather_by_day: dict[str, dict[str, Any]],
    has_weather: bool,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """
    Build strictly regular daily (`freq='D'`) long-format `context_df` and `future_df`
    DataFrames suitable for Chronos-2 / Chronos-3 `predict_df`.
    """
    hist_dates = [start_date + timedelta(days=i) for i in range((context_end - start_date).days + 1)]
    fut_dates = [forecast_start + timedelta(days=i) for i in range(horizon_days)]

    cov_cols = list(CALENDAR_COVARIATE_COLS) + (list(WEATHER_COVARIATE_COLS) if has_weather else [])

    def _day_cov_table(dates: list[date]) -> pd.DataFrame:
        recs = []
        for d in dates:
            iso = d.isoformat()
            row: dict[str, Any] = {"timestamp": pd.Timestamp(d)}
            row.update(build_calendar_features(d))
            if has_weather:
                w = weather_by_day[iso]
                for wc in WEATHER_COVARIATE_COLS:
                    row[wc] = float(w[wc])
            recs.append(row)
        df = pd.DataFrame(recs)
        for c in cov_cols:
            df[c] = df[c].astype(np.float32)
        return df

    hist_cov = _day_cov_table(hist_dates)
    fut_cov = _day_cov_table(fut_dates)

    ctx_frames: list[pd.DataFrame] = []
    fut_frames: list[pd.DataFrame] = []

    for pid in product_ids:
        item_id = f"{branch_id}::{pid}"
        y = np.array([sales_map.get((pid, d), 0.0) for d in hist_dates], dtype=np.float32)

        c_df = hist_cov.copy()
        c_df.insert(0, "item_id", item_id)
        c_df["target"] = y
        ctx_frames.append(c_df)

        f_df = fut_cov.copy()
        f_df.insert(0, "item_id", item_id)
        fut_frames.append(f_df)

    context_df = pd.concat(ctx_frames, ignore_index=True)
    future_df = pd.concat(fut_frames, ignore_index=True)
    return context_df, future_df, cov_cols


def load_chronos_pipeline(preferred_model_id: str) -> tuple[Any, str]:
    """Load Amazon Chronos pipeline on CPU, falling back cleanly if needed."""
    from chronos import BaseChronosPipeline

    candidates = []
    for m in (preferred_model_id.strip(), DEFAULT_MODEL_ID, FALLBACK_MODEL_ID):
        if m and m not in candidates:
            candidates.append(m)

    errors: list[str] = []
    for model_id in candidates:
        try:
            print(f"[STRUIX Chronos] Loading pretrained model: {model_id} (CPU)...")
            pipe = BaseChronosPipeline.from_pretrained(model_id, device_map="cpu")
            print(f"[STRUIX Chronos] Loaded {model_id} successfully.")
            return pipe, model_id
        except Exception as exc:
            errors.append(f"{model_id}: {exc}")
            print(f"[STRUIX Chronos] Failed loading {model_id}: {exc}")

    raise RuntimeError("Could not load any Amazon Chronos model: " + " | ".join(errors))


def _method_tag(model_id: str, has_weather: bool) -> str:
    low = model_id.lower()
    suffix = "weather" if has_weather else "calendar"
    if "chronos-3" in low:
        return f"chronos_3_{suffix}"
    if "chronos-2" in low:
        return f"chronos_2_{suffix}"
    return f"chronos_{suffix}"


def run_chronos_predict(
    pipeline: Any,
    context_df: pd.DataFrame,
    future_df: pd.DataFrame,
    horizon_days: int = HORIZON_DAYS,
) -> pd.DataFrame:
    """Invoke `pipeline.predict_df` with cross-learning when supported by the installed version."""
    kwargs: dict[str, Any] = {
        "future_df": future_df,
        "prediction_length": horizon_days,
        "quantile_levels": [0.1, 0.5, 0.9],
        "id_column": "item_id",
        "timestamp_column": "timestamp",
        "target": "target",
    }

    sig_params = inspect.signature(pipeline.predict_df).parameters
    joint_kwarg: str | None = None
    if "cross_learning" in sig_params:
        joint_kwarg = "cross_learning"
        kwargs["cross_learning"] = True
    elif "predict_batches_jointly" in sig_params:
        joint_kwarg = "predict_batches_jointly"
        kwargs["predict_batches_jointly"] = True

    try:
        pred_df = pipeline.predict_df(context_df, **kwargs)
    except Exception as exc:
        if joint_kwarg is not None:
            print(f"[STRUIX Chronos] Retrying without {joint_kwarg} due to: {exc}")
            kwargs.pop(joint_kwarg, None)
            pred_df = pipeline.predict_df(context_df, **kwargs)
        else:
            raise

    if "item_id" not in pred_df.columns or "timestamp" not in pred_df.columns:
        pred_df = pred_df.reset_index()
    if "target_name" in pred_df.columns:
        pred_df = pred_df[pred_df["target_name"].astype(str) == "target"].copy()
    return pred_df


def _pick_col(columns: Any, options: tuple[Any, ...]) -> Any:
    col_set = set(columns)
    for opt in options:
        if opt in col_set:
            return opt
    str_map = {str(c).strip(): c for c in columns}
    for opt in options:
        if str(opt) in str_map:
            return str_map[str(opt)]
    raise KeyError(f"None of expected columns {options} found in Chronos output: {list(columns)}")


def extract_forecast_rows(
    pred_df: pd.DataFrame,
    company_id: str,
    branch_id: str,
    method: str,
    gen_iso: str,
    pht_today: date,
) -> tuple[list[dict[str, Any]], float, float]:
    """Convert Chronos quantile output into Supabase `ai_forecasts` records."""
    c_p50 = _pick_col(pred_df.columns, ("0.5", 0.5, "0.50", "predictions"))
    c_p10 = _pick_col(pred_df.columns, ("0.1", 0.1, "0.10"))
    c_p90 = _pick_col(pred_df.columns, ("0.9", 0.9, "0.90"))

    rows: list[dict[str, Any]] = []
    today_iso = pht_today.isoformat()
    sum_next7 = 0.0
    sum_with_today = 0.0

    for rec in pred_df.to_dict(orient="records"):
        item_id = str(rec["item_id"])
        pid = item_id.split("::", 1)[1] if "::" in item_id else item_id
        ts = pd.Timestamp(rec["timestamp"]).date().isoformat()

        raw_p50 = max(0.0, _num(rec[c_p50]))
        raw_p10 = max(0.0, _num(rec[c_p10]))
        raw_p90 = max(0.0, _num(rec[c_p90]))

        # Enforce non-crossing probabilistic quantiles (p10 <= p50 <= p90)
        p10 = round(min(raw_p10, raw_p50), 2)
        p50 = round(raw_p50, 2)
        p90 = round(max(raw_p90, raw_p50), 2)

        if p50 < 0.01 and p90 < 0.05:
            continue

        sum_with_today += p50
        if ts > today_iso:
            sum_next7 += p50

        rows.append(
            {
                "company_id": company_id,
                "branch_id": branch_id,
                "product_id": pid,
                "forecast_date": ts,
                "units_p50": p50,
                "units_p10": p10,
                "units_p90": p90,
                "method": method,
                "generated_at": gen_iso,
            }
        )

    return rows, round(sum_next7, 1), round(sum_with_today, 1)


def _save_branch_forecasts(
    sb,
    branch_id: str,
    today_iso: str,
    end_iso: str,
    rows: list[dict[str, Any]],
) -> tuple[int, str | None]:
    """Replace the branch's [today .. today+7d] window cleanly once Chronos succeeds."""
    if not rows:
        return 0, None
    try:
        sb.table("ai_forecasts").delete().eq("branch_id", branch_id).gte(
            "forecast_date", today_iso
        ).lte("forecast_date", end_iso).execute()
        for chunk in _batched(rows, 400):
            sb.table("ai_forecasts").insert(chunk).execute()
        return len(rows), None
    except Exception as exc:
        try:
            for chunk in _batched(rows, 400):
                sb.table("ai_forecasts").upsert(
                    chunk,
                    on_conflict="branch_id,product_id,forecast_date",
                ).execute()
            return len(rows), None
        except Exception as exc2:
            return 0, f"delete+insert: {exc} | upsert: {exc2}"


def main() -> int:
    parser = argparse.ArgumentParser(description="STRUIX POS Amazon Chronos + Weather Forecaster")
    parser.add_argument("--model", default=os.getenv("CHRONOS_MODEL_ID", DEFAULT_MODEL_ID))
    parser.add_argument("--company-id", default=None, help="Optional single company UUID filter")
    parser.add_argument("--dry-run", action="store_true", help="Run forecasts without writing to Supabase")
    args = parser.parse_args()

    sb_url = os.getenv("SUPABASE_URL", "").strip()
    sb_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not sb_url or not sb_key:
        print("ERROR: SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY must be set.", file=sys.stderr)
        return 1

    sb = create_client(sb_url, sb_key)
    now_utc = datetime.now(timezone.utc)
    gen_iso = now_utc.isoformat()
    pht_today = now_utc.astimezone(PHT_TZ).date()
    context_end = pht_today - timedelta(days=1)
    min_date = context_end - timedelta(days=MAX_HISTORY_DAYS - 1)
    forecast_end = pht_today + timedelta(days=HORIZON_DAYS - 1)

    branches = _load_active_branches(sb, company_id=args.company_id)
    if not branches:
        print("[STRUIX Chronos] No active branches found.")
        return 0

    pipeline, loaded_model_id = load_chronos_pipeline(args.model)
    summary: list[dict[str, Any]] = []
    any_save_error = False

    for b in branches:
        bid = str(b.get("id") or "").strip()
        cid = str(b.get("company_id") or "").strip()
        bname = str(b.get("branch_name") or bid).strip()
        tz_name = str(b.get("timezone") or "Asia/Manila").strip()
        lat = b.get("latitude")
        lon = b.get("longitude")
        if not bid or not cid:
            continue

        # Load non-deleted products for this branch
        prod_rows = (
            sb.table("products")
            .select("id, name, is_deleted")
            .eq("branch_id", bid)
            .execute()
            .data
            or []
        )
        active_pids = {str(p["id"]) for p in prod_rows if p.get("id") and p.get("is_deleted") is not True}

        sales_map, earliest = _load_branch_sales_history(sb, bid, min_date, context_end)
        if not sales_map or earliest is None:
            summary.append(
                {
                    "branch": bname,
                    "company_id": cid,
                    "status": "skipped_no_history",
                }
            )
            continue

        span_days = (context_end - earliest).days + 1
        if span_days < MIN_CONTEXT_DAYS:
            summary.append(
                {
                    "branch": bname,
                    "company_id": cid,
                    "status": "skipped_short_history",
                    "history_days": span_days,
                    "min_required": MIN_CONTEXT_DAYS,
                }
            )
            continue

        sold_pids = sorted({pid for (pid, _) in sales_map.keys() if (not active_pids or pid in active_pids)})
        if not sold_pids:
            sold_pids = sorted({pid for (pid, _) in sales_map.keys()})

        weather_by_day, has_weather, weather_err = fetch_branch_weather(
            latitude=lat,
            longitude=lon,
            start_date=earliest,
            end_date=forecast_end,
            today=pht_today,
            tz_name=tz_name,
        )
        if not has_weather:
            print(f"[STRUIX Chronos] {bname}: weather unavailable ({weather_err}); using calendar covariates only.")
        elif weather_err:
            print(f"[STRUIX Chronos] {bname}: partial weather warning ({weather_err}).")

        context_df, future_df, cov_cols = build_branch_dataframes(
            branch_id=bid,
            product_ids=sold_pids,
            sales_map=sales_map,
            start_date=earliest,
            context_end=context_end,
            forecast_start=pht_today,
            horizon_days=HORIZON_DAYS,
            weather_by_day=weather_by_day,
            has_weather=has_weather,
        )

        pred_df = run_chronos_predict(pipeline, context_df, future_df, horizon_days=HORIZON_DAYS)
        method = _method_tag(loaded_model_id, has_weather)
        rows, sum_next7, sum_with_today = extract_forecast_rows(
            pred_df=pred_df,
            company_id=cid,
            branch_id=bid,
            method=method,
            gen_iso=gen_iso,
            pht_today=pht_today,
        )

        saved_count = len(rows)
        save_err = None
        if not args.dry_run:
            saved_count, save_err = _save_branch_forecasts(
                sb=sb,
                branch_id=bid,
                today_iso=pht_today.isoformat(),
                end_iso=forecast_end.isoformat(),
                rows=rows,
            )
            if save_err:
                any_save_error = True
                print(f"[STRUIX Chronos] ERROR saving {bname}: {save_err}", file=sys.stderr)

        summary.append(
            {
                "branch": bname,
                "branch_id": bid,
                "company_id": cid,
                "status": "dry_run" if args.dry_run else ("error" if save_err else "ok"),
                "model": loaded_model_id,
                "method": method,
                "has_weather": has_weather,
                "weather_warning": weather_err,
                "coords": [lat, lon] if (lat is not None and lon is not None) else None,
                "history_range": f"{earliest.isoformat()}..{context_end.isoformat()}",
                "history_days": span_days,
                "products_forecasted": len(sold_pids),
                "covariates_count": len(cov_cols),
                "rows_saved": saved_count,
                "expected_next_7d_units": sum_next7,
                "expected_incl_today_units": sum_with_today,
                "save_error": save_err,
            }
        )

    print(
        json.dumps(
            {
                "ok": not any_save_error,
                "as_of_date": pht_today.isoformat(),
                "model": loaded_model_id,
                "branches": summary,
            },
            indent=2,
            default=str,
        )
    )
    return 1 if any_save_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
