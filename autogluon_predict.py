"""
autogluon_predict.py
====================
Weekly average prediction for Kalshi betting.

Uses the production model from autogluon_full.py.
Uses the EXACT SAME feature pipeline for inference as training.

Prediction pipeline:
  1. Tabular AutoGluon (autoregressive Monday chain for correct lag features)
  2. TS3 shadow model + yoy_delta (deterministic) for each predicted day
  3. Per-regime ensemble weights  (ensemble_experiment/normal_weight_search.py)
  4. Weekly σ from per-regime daily σ of the days left to predict

Prerequisites:
    - Run autogluon_full.py first (trains model + generates OOF)
    - Run build_features.py first (generates master_features.csv)
    - Run train_shadow_models.py first (TS3 for ensemble routing)

Usage:
    python autogluon_predict.py
    python autogluon_predict.py --thresholds 2.5 2.55 2.6 2.65

Outputs to output_autogluon_predict/
"""

import warnings
warnings.filterwarnings("ignore")

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
import shutil

from autogluon.tabular import TabularPredictor

from build_features import (
    load_master, build_features_from_df,
    get_feature_columns, TARGET_COL,
)
from production_router import (
    classify_regime, storm_alpha_for,
    get_major_holiday_dates, days_to_prior_and_next_major,
)

OUT_DIR = Path("./output_autogluon_predict")
OUT_DIR.mkdir(exist_ok=True)


def _move_if_exists(src: Path, dst: Path) -> None:
    if src.exists():
        shutil.move(src, dst)

EVAL_MODEL_DIR = Path("./output_autogluon_best/ag_final")
FEATURE_IMPORTANCE_PATH = Path("./output_autogluon_best/feature_importance.csv")
SHADOW_MODELS_DIR = Path("./output_router_shadow/models")

DEFAULT_THRESHOLDS = [2.20, 2.25, 2.30, 2.35, 2.40, 2.45, 2.5, 2.55, 2.6, 2.65, 2.7, 2.75, 2.8]  # in millions
TOP_N_DRIVERS = 5  # number of features to ablate for the dashboard explainability panel

# Per-regime ensemble weights (tab, ts3, yoy_delta, anchor)
# Source: ensemble_experiment/normal_weight_search.py — LOO grid/NNLS.
# STORM: None → production_router's smooth α-blend with weather_penalized_anchor
# Re-fit 2026-09-22 after fixing a day-of-week misalignment bug in
# recent_vol_vs_lag365_7d/14d, lag365_error_7d, and lag365_residual_anchor
# (build_features.py) and retraining TS3 on the corrected covariates — ts3's
# honest OOF error rose enough that it now gets zero weight in NORMAL and
# SHOULDER_POST. Kept in sync with daily_predict.py's ENSEMBLE_WEIGHTS.
#
# NORMAL is split 2026-09-28 on build_features.yoy_delta_trend_available (see
# production_router.py's docstring/NORMAL_YOY_*_WEIGHTS for the full writeup
# and LOO evidence — these two tuples mirror that file exactly):
#   UNAVAILABLE — D (or a delta_1 lookback anchor) is holiday-adjacent, so
#   yoy_delta has degraded to a naive last-year lookup; == old NORMAL weights.
#   AVAILABLE — trend-correction term carries real signal; yoy_delta earns
#   real weight (LOO MAE -8.4% vs the old equal 4-way split on this bucket).
ENSEMBLE_WEIGHTS = {
    "NORMAL_YOY_UNAVAILABLE": (0.600, 0.000, 0.000, 0.400),
    # Re-fit 2026-09-30 after rebuilding yoy_delta (5-week drop-variant,
    # holiday-safe base — build_features.add_yoy_delta_feature). LOO weight
    # search over the 4 models on all 225 normal OOF days puts the largest
    # weight on the repaired yoy_delta. (tab, ts3, yoy_delta, anchor)
    "NORMAL_YOY_AVAILABLE":   (0.350, 0.000, 0.450, 0.200),
    "SHOULDER_PRE": (0.333, 0.333, 0.000, 0.333),
    "SHOULDER_POST":(0.500, 0.000, 0.000, 0.500),
    "PEAK_HOLIDAY": (1.000, 0.000, 0.000, 0.000),
    "STORM":        None,
    # Same as NORMAL_YOY_UNAVAILABLE for now (tagged for analysis, not yet re-tuned).
    "STORM_ECHO":   (0.600, 0.000, 0.000, 0.400),
}

# NORMAL_YOY_UNAVAILABLE weights can be refreshed dynamically without a code
# edit — see ensemble_experiment/refresh_normal_weights.py, which fits a
# 50/50 blend of full-history-to-date and last-30-day weights and writes
# this file. Retargeted 2026-09-28 from the old unsplit "NORMAL" key to
# NORMAL_YOY_UNAVAILABLE (its 3-effective-model composition — tab/ts3/anchor,
# yoy=0 — is the direct analog of what this refresh script was fitting
# before the split). refresh_normal_weights.py itself hasn't been updated to
# be yoy-availability-aware yet, so treat this path as still describing the
# pre-split "NORMAL" population until it is.
_DYNAMIC_NORMAL_WEIGHTS_PATH = Path("./ensemble_experiment/output/dynamic_normal_weights.json")
if _DYNAMIC_NORMAL_WEIGHTS_PATH.exists():
    try:
        with open(_DYNAMIC_NORMAL_WEIGHTS_PATH) as _f:
            _dyn = json.load(_f)
        ENSEMBLE_WEIGHTS["NORMAL_YOY_UNAVAILABLE"] = tuple(_dyn["weights_tuple"])
        print(f"[ensemble] Loaded dynamic NORMAL_YOY_UNAVAILABLE weights from "
              f"{_DYNAMIC_NORMAL_WEIGHTS_PATH.name} (generated {_dyn.get('generated_at', '?')}): "
              f"{ENSEMBLE_WEIGHTS['NORMAL_YOY_UNAVAILABLE']}")
    except Exception as _e:
        print(f"[ensemble] WARNING: failed to load dynamic NORMAL_YOY_UNAVAILABLE weights ({_e}); "
              f"using hardcoded default")

PREDICTION_HISTORY_PATH = OUT_DIR / "prediction_history.csv"

# Daily σ of the ensemble residual per regime, from the Nov 2025-Nov 2026 tabular
# OOF blended with run-time yoy_delta/anchor (SHOULDER_PRE measured as 50/50
# tab/anchor). STORM had 2 days in that window, so it keeps its earlier σ.
# STORM_ECHO shares NORMAL's. daily_predict.py imports this table; the
# dashboard's PLATT_SIGMA holds a copy.
REGIME_SIGMA = {
    "NORMAL_YOY_UNAVAILABLE": 68_700,
    "NORMAL_YOY_AVAILABLE":   68_700,
    "SHOULDER_PRE":  99_300,
    "SHOULDER_POST": 87_100,
    "PEAK_HOLIDAY":  112_500,
    "STORM":         85_228,
    "STORM_ECHO":    68_700,
}

# Correlation between the misses of two days in the same week. Neighboring
# normal days measure 0.29 and weekly totals imply 0.18-0.27.
WEEKLY_RHO = 0.25

ITEM_ID = "tsa"


# ==========================================================================
# Load model from autogluon_evaluate
# ==========================================================================
def load_eval_model():
    if not EVAL_MODEL_DIR.exists():
        raise FileNotFoundError(
            f"Model not found at {EVAL_MODEL_DIR}\n"
            f"Run autogluon_evaluate.py first to train the model."
        )

    predictor_pkl = EVAL_MODEL_DIR / "predictor.pkl"
    if not predictor_pkl.exists():
        raise FileNotFoundError(
            f"Model incomplete at {EVAL_MODEL_DIR} (no predictor.pkl)\n"
            f"Re-run autogluon_evaluate.py to train the model."
        )

    print(f"  Loading model from {EVAL_MODEL_DIR}")
    predictor = TabularPredictor.load(str(EVAL_MODEL_DIR))
    return predictor


# ==========================================================================
# Shadow model helpers (TS3; yoy_delta needs no trained model — see
# build_features.add_yoy_delta_feature / pred_yoy_delta column)
# ==========================================================================
def _load_shadow_models():
    """Load the TS3 shadow model. Returns (ts3, meta) or (None, None)."""
    ts3_path          = SHADOW_MODELS_DIR / "ts3_predictor"
    feature_cols_path = SHADOW_MODELS_DIR / "feature_cols.json"

    if not all(p.exists() for p in [ts3_path, feature_cols_path]):
        return None, None

    from autogluon.timeseries import TimeSeriesPredictor
    ts3  = TimeSeriesPredictor.load(str(ts3_path))
    with open(feature_cols_path) as f:
        meta = json.load(f)
    return ts3, meta


def _get_ts3_pred(target_date, feature_df, ts3, meta, chained_preds=None):
    """Get the TS3 prediction for a single date.

    TS3 was trained with prediction_length=1, so it can only ever forecast the
    single day right after its history ends. To reach days later in the week,
    `chained_preds` (a {date: predicted_target} dict of TS3's own prior outputs
    for this run) is used to fill the gap between the last real actual and
    target_date, so each call is still a valid 1-step-ahead forecast — just
    chained forward on its own predictions, autoregressively.
    """
    from autogluon.timeseries import TimeSeriesDataFrame

    row = feature_df[feature_df["Date"] == target_date]
    if row.empty:
        return None

    ts3_covs = [c for c in meta["ts3_covariates"] if c in feature_df.columns]
    history = feature_df[feature_df["Date"] < target_date][
        ["Date", TARGET_COL] + ts3_covs
    ].copy()
    if chained_preds:
        for dt, val in chained_preds.items():
            history.loc[history["Date"] == dt, TARGET_COL] = val
    history = history.dropna(subset=[TARGET_COL])
    history["item_id"] = ITEM_ID
    history = history.rename(columns={"Date": "timestamp", TARGET_COL: "target"})
    history_ts = TimeSeriesDataFrame.from_data_frame(
        history, id_column="item_id", timestamp_column="timestamp"
    )
    future_row = feature_df[feature_df["Date"] == target_date][["Date"] + ts3_covs].copy()
    future_row["item_id"] = ITEM_ID
    future_row = future_row.rename(columns={"Date": "timestamp"})
    known_cov = TimeSeriesDataFrame.from_data_frame(
        future_row, id_column="item_id", timestamp_column="timestamp"
    )
    forecast = ts3.predict(history_ts, known_covariates=known_cov)
    col = "mean" if "mean" in forecast.columns else forecast.columns[0]
    return float(forecast.iloc[0][col])


def _route_day(target_date, tabular_pred, ts3_pred, yoy_delta_pred, feature_df):
    """Apply regime classification + ensemble weights for one day.
    Returns (pred_ensemble, regime).
    """
    row = feature_df[feature_df["Date"] == target_date]
    if row.empty:
        storm_flag, impact_sq, storm_echo = 0, 0.0, 0
        anchor_val = tabular_pred
        weather_anch = tabular_pred
        yoy_trend_available = 1
    else:
        row = row.iloc[0]
        storm_flag   = int(row.get("storm_severe_flag", 0) or 0)
        impact_sq    = float(row.get("storm_impact_sq", 0.0) or 0.0)
        storm_echo   = int(row.get("storm_echo_flag", 0) or 0)
        anchor_val   = float(row.get("anchor_master", tabular_pred) or tabular_pred)
        weather_anch = float(row.get("weather_penalized_anchor", tabular_pred) or tabular_pred)
        yoy_trend_available = int(row.get("yoy_delta_trend_available", 1) or 0)

    holidays = get_major_holiday_dates(
        [target_date.year - 1, target_date.year, target_date.year + 1, target_date.year + 2]
    )
    days_prior, days_next = days_to_prior_and_next_major(target_date, holidays=holidays)

    regime = classify_regime(
        storm_severe_flag=storm_flag,
        storm_impact_sq=impact_sq,
        days_to_prior_major=days_prior,
        days_to_next_major=days_next,
        storm_echo_flag=storm_echo,
        yoy_delta_trend_available=yoy_trend_available,
    )

    if regime == "STORM":
        a = storm_alpha_for(impact_sq)
        pred_ensemble = a * tabular_pred + (1 - a) * weather_anch
    else:
        wt, ws, wy, wa = ENSEMBLE_WEIGHTS[regime]
        ts3_v         = ts3_pred       if ts3_pred       is not None else tabular_pred
        yoy_delta_v   = yoy_delta_pred if yoy_delta_pred is not None else tabular_pred
        pred_ensemble = wt * tabular_pred + ws * ts3_v + wy * yoy_delta_v + wa * anchor_val

    return pred_ensemble, regime


# ==========================================================================
# Weekly uncertainty
# ==========================================================================
def weekly_avg_std_from_regimes(regimes):
    """σ of the weekly average, given the regime of each day left to predict."""
    n = len(regimes)
    if n == 0:
        return 0.0
    total_var = sum(REGIME_SIGMA[r] ** 2 for r in regimes)
    return float(np.sqrt(total_var * (1 + (n - 1) * WEEKLY_RHO))) / 7


# ==========================================================================
# Load raw data for inference
# ==========================================================================
def load_raw_data():
    from build_features import TSA_PATH, WEATHER_PATH, START_DATE

    tsa = pd.read_csv(TSA_PATH)
    tsa.columns = [c.strip() for c in tsa.columns]
    tsa["Date"] = pd.to_datetime(tsa["Date"])
    tsa = tsa.sort_values("Date").drop_duplicates("Date")
    tsa = tsa[tsa["Date"] >= pd.to_datetime(START_DATE)].copy()

    weather = pd.read_csv(WEATHER_PATH)
    weather.columns = [c.strip() for c in weather.columns]
    weather.rename(columns={"date": "Date"}, inplace=True)
    if "Date" not in weather.columns and "ate" in weather.columns:
        weather.rename(columns={"ate": "Date"}, inplace=True)
    weather["Date"] = pd.to_datetime(weather["Date"])
    weather = weather.sort_values("Date").drop_duplicates("Date")

    print(f"  TSA data: {len(tsa)} days ({tsa['Date'].min().date()} → {tsa['Date'].max().date()})")
    print(f"  Weather:  {len(weather)} days ({weather['Date'].min().date()} → {weather['Date'].max().date()})")

    last_tsa = tsa["Date"].max()
    future_weather = weather[weather["Date"] > last_tsa]
    if len(future_weather) > 0:
        print(f"  Weather forecasts: {len(future_weather)} future days "
              f"(through {future_weather['Date'].max().date()})")

    return tsa, weather


# ==========================================================================
# Build features for a future date using the REAL pipeline
# ==========================================================================
def build_features_for_date(target_date, raw_tsa_df, weather_df, predictions):
    """
    Build a complete feature row for target_date by:
    1. Appending all prior predictions to raw TSA data
    2. Appending target_date with NaN volume
    3. Merging with weather
    4. Running the full feature pipeline
    5. Extracting the target date's feature row
    """
    tsa_extended = raw_tsa_df.copy()

    # Use date objects for reliable comparison (avoids Timestamp vs datetime64 issues)
    existing_dates = set(pd.to_datetime(tsa_extended["Date"]).dt.date)

    # Append prior predictions as if they were actual data
    for pred_date, pred_vol in sorted(predictions.items()):
        pred_date = pd.Timestamp(pred_date)
        if pred_date.date() not in existing_dates:
            new_row = pd.DataFrame({"Date": [pred_date], TARGET_COL: [pred_vol]})
            tsa_extended = pd.concat([tsa_extended, new_row], ignore_index=True)
            existing_dates.add(pred_date.date())

    # Append target date with NaN volume
    target_ts = pd.Timestamp(target_date)
    if target_ts.date() not in existing_dates:
        new_row = pd.DataFrame({"Date": [target_ts], TARGET_COL: [np.nan]})
        tsa_extended = pd.concat([tsa_extended, new_row], ignore_index=True)

    tsa_extended = tsa_extended.sort_values("Date").reset_index(drop=True)

    # Merge with weather
    merged = tsa_extended.merge(weather_df, on="Date", how="left")
    merged = merged.sort_values("Date").reset_index(drop=True)

    # Run the FULL feature pipeline
    featured = build_features_from_df(merged, verbose=False)

    # Extract the row for target_date (use .dt.date for reliable match)
    target_row = featured[pd.to_datetime(featured["Date"]).dt.date == target_ts.date()]

    if target_row.empty:
        raise ValueError(f"Target date {target_date} not found after feature pipeline")

    return target_row


# ==========================================================================
# Determine current week boundaries
# ==========================================================================
def get_current_week_info(tsa_df):
    last_date = tsa_df["Date"].max()

    days_since_monday = last_date.dayofweek
    week_monday = last_date - pd.Timedelta(days=days_since_monday)

    # If entire week is complete, advance to next week
    dates_in_df = set(tsa_df["Date"].dt.date)
    week_dates_check = [week_monday + pd.Timedelta(days=i) for i in range(7)]
    all_present = all(d.date() in dates_in_df for d in week_dates_check)

    if all_present:
        week_monday = week_monday + pd.Timedelta(days=7)
        print(f"  Last week complete — predicting next week")

    week_sunday = week_monday + pd.Timedelta(days=6)

    week_dates = [week_monday + pd.Timedelta(days=i) for i in range(7)]
    day_names = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]

    actual_days = {}
    predict_days = []

    for i, d in enumerate(week_dates):
        ts = pd.Timestamp(d)
        if ts.date() in dates_in_df:
            vol = tsa_df.loc[tsa_df["Date"].dt.date == ts.date(), TARGET_COL].values[0]
            actual_days[ts] = vol
        else:
            predict_days.append(ts)

    return week_monday, week_sunday, week_dates, day_names, actual_days, predict_days


# ==========================================================================
# Weekly forecast
# ==========================================================================
def weekly_forecast(predictor, master_df, raw_tsa_df, weather_df,
                     ts3=None, meta=None):
    shadow_available = ts3 is not None
    feature_cols = get_feature_columns(master_df)
    week_monday, week_sunday, week_dates, day_names, actual_days, predict_days = \
        get_current_week_info(raw_tsa_df)

    n_actual  = len(actual_days)
    n_predict = len(predict_days)

    print(f"\n  Current week: {week_monday.date()} (Mon) → {week_sunday.date()} (Sun)")
    print(f"  Actual days:     {n_actual}")
    print(f"  Days to predict: {n_predict}")

    # Build full (prune=False) feature_df for ts3/yoy_delta — uses actual TSA
    # history, no autoregressive injection needed for these models.
    feature_df_full = None
    if n_predict > 0:
        try:
            merged = raw_tsa_df.copy().merge(weather_df, on="Date", how="left")
            existing_dates = set(pd.to_datetime(merged["Date"]).dt.date)
            for d in week_dates:
                ts = pd.Timestamp(d)
                if ts.date() not in existing_dates:
                    merged = pd.concat(
                        [merged, pd.DataFrame({"Date": [ts], TARGET_COL: [np.nan]})],
                        ignore_index=True,
                    )
            merged = merged.sort_values("Date").reset_index(drop=True)
            feature_df_full = build_features_from_df(merged, verbose=False, prune=False)
            feature_df_full["Date"] = pd.to_datetime(feature_df_full["Date"])
        except Exception as exc:
            print(f"  WARNING: could not build feature_df for routing ({exc})")
            feature_df_full = None

    predictions = {}
    for d, v in actual_days.items():
        predictions[d] = v

    ts3_chain = {}  # {date: TS3's own prior prediction}, chained forward across the week

    daily_results = []

    print(f"\n  {'Day':>12} {'Date':>12}  {'Status':>10}  {'Prediction':>12}  {'Regime':>12}")
    print("  " + "-" * 68)

    for i, d in enumerate(week_dates):
        ts       = pd.Timestamp(d)
        day_name = day_names[i]

        if ts in actual_days:
            vol = actual_days[ts]
            print(f"  {day_name:>12} {ts.date()}  {'ACTUAL':>10}  {vol:>12,.0f}  {'—':>12}")
            daily_results.append({
                "Date": ts, "day_name": day_name, "status": "actual",
                "volume": vol, "pred_tabular": vol, "regime": "ACTUAL",
            })
        else:
            print(f"  {day_name:>12} {ts.date()}  building...", end="", flush=True)

            # 1. Tabular prediction (autoregressive chain for correct lag features)
            target_row   = build_features_for_date(ts, raw_tsa_df, weather_df, predictions)
            row_features = target_row[feature_cols].copy()
            pred         = predictor.predict(row_features)
            tabular_pred = float(pred.iloc[0]) if hasattr(pred, "iloc") else float(pred)

            # 2a. Regime classification — depends only on date + storm flags +
            #     the (deterministic, calendar-driven) yoy_delta_trend_available
            #     flag, so always compute it independent of ts3/yoy_delta model
            #     availability (whether the shadow model loaded, etc).
            storm_flag, impact_sq, yoy_trend_available = 0, 0.0, 1
            if feature_df_full is not None:
                row = feature_df_full[feature_df_full["Date"] == ts]
                if not row.empty:
                    storm_flag = int(row.iloc[0].get("storm_severe_flag", 0) or 0)
                    impact_sq  = float(row.iloc[0].get("storm_impact_sq", 0.0) or 0.0)
                    yoy_trend_available = int(row.iloc[0].get("yoy_delta_trend_available", 1) or 0)
            holidays = get_major_holiday_dates(
                [ts.year - 1, ts.year, ts.year + 1, ts.year + 2]
            )
            days_prior, days_next = days_to_prior_and_next_major(ts, holidays=holidays)
            regime = classify_regime(
                storm_severe_flag=storm_flag,
                storm_impact_sq=impact_sq,
                days_to_prior_major=days_prior,
                days_to_next_major=days_next,
                yoy_delta_trend_available=yoy_trend_available,
            )

            # 2b. Ensemble blend (ts3 + yoy_delta + per-regime weights). yoy_delta
            #     is deterministic (needs only feature_df_full); ts3 additionally
            #     needs the shadow model. If either is unavailable, fall back to
            #     tabular_pred for that component — but keep the correctly-
            #     classified regime from 2a.
            pred_vol       = tabular_pred
            ts3_pred       = None
            yoy_delta_pred = None
            anchor_pred    = None
            if feature_df_full is not None:
                try:
                    row = feature_df_full[feature_df_full["Date"] == ts]
                    if not row.empty:
                        yd = row.iloc[0].get("pred_yoy_delta", np.nan)
                        yoy_delta_pred = float(yd) if pd.notna(yd) else None
                        anchor_pred = float(row.iloc[0].get("anchor_master", np.nan) or np.nan)
                        if np.isnan(anchor_pred):
                            anchor_pred = None
                    if shadow_available:
                        try:
                            ts3_pred = _get_ts3_pred(ts, feature_df_full, ts3, meta,
                                                      chained_preds=ts3_chain)
                            if ts3_pred is not None:
                                ts3_chain[ts] = ts3_pred
                        except Exception:
                            pass   # ts3 unavailable; _route_day handles None
                    pred_vol, _regime_from_route = _route_day(
                        ts, tabular_pred, ts3_pred, yoy_delta_pred, feature_df_full
                    )
                except Exception:
                    pass   # keep tabular_pred; regime already set above

            predictions[ts] = pred_vol

            print(f"\r  {day_name:>12} {ts.date()}  {'PREDICTED':>10}  {pred_vol:>12,.0f}  {regime:>22}")
            daily_results.append({
                "Date": ts, "day_name": day_name, "status": "predicted",
                "volume": pred_vol, "pred_tabular": tabular_pred, "regime": regime,
                "pred_ts3": ts3_pred, "pred_yoy_delta": yoy_delta_pred, "pred_anchor": anchor_pred,
            })

    results_df = pd.DataFrame(daily_results)

    # ── Weekly average ────────────────────────────────────────────────
    weekly_total = results_df["volume"].sum()
    weekly_avg   = weekly_total / 7

    # ── Weekly uncertainty ────────────────────────────────────────────
    predicted_regimes = results_df.loc[results_df["status"] == "predicted", "regime"].tolist()
    weekly_avg_std = weekly_avg_std_from_regimes(predicted_regimes)

    return results_df, weekly_avg, weekly_avg_std, n_actual, n_predict


# ==========================================================================
# Kalshi odds
# ==========================================================================
def compute_kalshi_odds(weekly_avg, weekly_avg_std, thresholds_millions):
    print(f"\n{'=' * 82}")
    print(f"KALSHI ODDS")
    print("=" * 82)
    print(f"\n  Weekly avg prediction:  {weekly_avg:>12,.0f}  ({weekly_avg/1e6:.4f}M)")
    print(f"  Weekly avg std:         {weekly_avg_std:>12,.0f}  ({weekly_avg_std/1e6:.4f}M)")

    if weekly_avg_std <= 0:
        print(f"\n  All days are actual — weekly average is known with certainty.")
        print(f"  Weekly average = {weekly_avg/1e6:.4f}M")
        for t in thresholds_millions:
            result = "OVER" if weekly_avg > t * 1e6 else "UNDER"
            print(f"    {t:.2f}M: {result}")
        return

    print(f"\n  {'Threshold':>12}  {'P(Over)':>10}  {'P(Under)':>10}")
    print("  " + "-" * 36)

    for t in thresholds_millions:
        threshold = t * 1e6
        z = (threshold - weekly_avg) / weekly_avg_std
        p_over = 1 - stats.norm.cdf(z)
        p_under = stats.norm.cdf(z)
        print(f"  {t:>10.2f}M  {p_over:>10.1%}  {p_under:>10.1%}")


# ==========================================================================
# Feature attribution for "Why the model predicts this"
# ==========================================================================
def attribute_features(
    predictor,
    master_df,
    results_df,
    raw_tsa_df,
    weather_df,
    n_top=TOP_N_DRIVERS,
):
    """Leave-one-out feature attribution for the predicted days of the week.

    For each top-N feature (by training-time permutation importance):
        contribution[feature] = Σ (baseline_pred - ablated_pred) / 7
    summed across the week's predicted days. `ablated_pred` replaces the
    feature with its training-set median; the result is a signed contribution
    to the weekly average, in passengers.
    """
    if not FEATURE_IMPORTANCE_PATH.exists():
        print(f"  WARNING: feature_importance.csv not found at {FEATURE_IMPORTANCE_PATH}")
        return pd.DataFrame()

    importance = pd.read_csv(FEATURE_IMPORTANCE_PATH, index_col=0)
    feature_cols = get_feature_columns(master_df)
    valid = [f for f in importance.index if f in feature_cols]
    top_features = valid[:n_top]
    if not top_features:
        return pd.DataFrame()

    medians = master_df[top_features].median()

    predict_rows = results_df[results_df["status"] == "predicted"]
    if predict_rows.empty:
        print(f"  All days are actual — no features to attribute.")
        return pd.DataFrame()

    # Rebuild the predictions dict from the final results so each day's feature
    # row reflects the full autoregressive chain that produced results_df.
    predictions = {pd.Timestamp(r["Date"]): float(r["volume"]) for _, r in results_df.iterrows()}

    feature_rows = {}
    for _, r in predict_rows.iterrows():
        ts = pd.Timestamp(r["Date"])
        target = build_features_for_date(ts, raw_tsa_df, weather_df, predictions)
        feature_rows[ts] = target[feature_cols].copy()

    # Baseline re-predictions for each predict day. These should match
    # results_df volumes exactly; we re-run them so the attribution math is
    # internally consistent with the ablated calls.
    baseline_preds = {}
    for ts, fr in feature_rows.items():
        p = predictor.predict(fr)
        baseline_preds[ts] = float(p.iloc[0]) if hasattr(p, "iloc") else float(p)

    records = []
    for feat in top_features:
        delta_total = 0.0
        for ts, fr in feature_rows.items():
            ablated = fr.copy()
            ablated[feat] = medians[feat]
            p = predictor.predict(ablated)
            ablated_pred = float(p.iloc[0]) if hasattr(p, "iloc") else float(p)
            delta_total += baseline_preds[ts] - ablated_pred

        contribution_weekly_avg = delta_total / 7.0

        # Representative value from the first predict day's feature row.
        first_ts = next(iter(feature_rows))
        current_val = float(feature_rows[first_ts][feat].iloc[0])

        records.append({
            "feature": feat,
            "contribution_passengers": round(contribution_weekly_avg),
            "current_value": current_val,
            "baseline_value": float(medians[feat]),
            "importance_rank": int(list(importance.index).index(feat)) + 1,
            "importance_passengers": round(float(importance.loc[feat, "importance"])),
        })

    df = pd.DataFrame(records)
    df = df.reindex(df["contribution_passengers"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return df


# ==========================================================================
# Main
# ==========================================================================
def main():
    parser = argparse.ArgumentParser(description="Weekly average prediction for Kalshi")
    parser.add_argument("--thresholds", type=float, nargs="+",
                        default=DEFAULT_THRESHOLDS,
                        help="Kalshi thresholds in millions (default: 2.5 2.55 2.6)")
    args = parser.parse_args()

    # ── Load data ─────────────────────────────────────────────────────
    print(f"{'=' * 82}")
    print("Loading Data")
    print("=" * 82)

    master_df = load_master()
    print(f"  Master features: {len(master_df):,} rows, {len(get_feature_columns(master_df))} features")

    raw_tsa_df, weather_df = load_raw_data()
    last_date = raw_tsa_df["Date"].max()
    print(f"  Last TSA date: {last_date.date()} ({last_date.strftime('%A')})")

    # ── Load model ────────────────────────────────────────────────────
    print(f"\n{'=' * 82}")
    print("Model")
    print("=" * 82)
    predictor = load_eval_model()

    # ── Shadow models (TS3) ────────────────────────────────────────────
    print(f"\n{'=' * 82}")
    print("Shadow Models (ensemble routing)")
    print("=" * 82)
    ts3, meta = _load_shadow_models()
    if ts3 is not None:
        print(f"  Loaded TS3 from {SHADOW_MODELS_DIR}")
    else:
        print(f"  Shadow model not found — falling back to tabular-only routing.")
        print(f"  Run train_shadow_models.py to enable full ensemble.")

    # ── Weekly forecast ───────────────────────────────────────────────
    print(f"\n{'=' * 82}")
    print("WEEKLY FORECAST")
    print("=" * 82)

    results_df, weekly_avg, weekly_avg_std, n_actual, n_predict = \
        weekly_forecast(predictor, master_df, raw_tsa_df, weather_df,
                        ts3=ts3, meta=meta)

    # ── Summary ───────────────────────────────────────────────────────
    weekly_total = results_df["volume"].sum()

    print(f"\n  {'─' * 66}")
    print(f"  Weekly total:       {weekly_total:>12,.0f}")
    print(f"  Weekly average:     {weekly_avg:>12,.0f}  ({weekly_avg/1e6:.4f}M)")
    print(f"  Confidence:         {n_actual}/7 days actual, {n_predict}/7 predicted")

    if "regime" in results_df.columns:
        regime_counts = results_df[results_df["status"] == "predicted"]["regime"].value_counts()
        print(f"  Predicted regimes:  {dict(regime_counts)}")

    if weekly_avg_std > 0:
        print(f"\n  Weekly avg σ (regime):  {weekly_avg_std:>10,.0f}")
        ci90_low  = weekly_avg - 1.645 * weekly_avg_std
        ci90_high = weekly_avg + 1.645 * weekly_avg_std
        print(f"  90% CI:             [{ci90_low/1e6:.4f}M — {ci90_high/1e6:.4f}M]")

    # ── Kalshi odds ───────────────────────────────────────────────────
    compute_kalshi_odds(weekly_avg, weekly_avg_std, args.thresholds)

    # ── Save ──────────────────────────────────────────────────────────
    _move_if_exists(OUT_DIR / "weekly_forecast.csv", OUT_DIR / "prev_weekly_forecast.csv")
    results_df.to_csv(OUT_DIR / "weekly_forecast.csv", index=False)

    summary = pd.DataFrame([{
        "week_monday":                results_df["Date"].iloc[0],
        "week_sunday":                results_df["Date"].iloc[-1],
        "n_actual":                   n_actual,
        "n_predicted":                n_predict,
        "weekly_total":               weekly_total,
        "weekly_avg":                 weekly_avg,
        "weekly_avg_millions":        weekly_avg / 1e6,
        "weekly_avg_std":             weekly_avg_std,
        "weekly_avg_std_millions":    weekly_avg_std / 1e6,
    }])

    for t in args.thresholds:
        if weekly_avg_std > 0:
            z = (t * 1e6 - weekly_avg) / weekly_avg_std
            summary[f"p_over_{t}M"]  = 1 - stats.norm.cdf(z)
            summary[f"p_under_{t}M"] = stats.norm.cdf(z)
        else:
            summary[f"p_over_{t}M"]  = 1.0 if weekly_avg > t * 1e6 else 0.0
            summary[f"p_under_{t}M"] = 1.0 if weekly_avg <= t * 1e6 else 0.0

    _move_if_exists(OUT_DIR / "weekly_summary.csv", OUT_DIR / "prev_weekly_summary.csv")
    summary.to_csv(OUT_DIR / "weekly_summary.csv", index=False)

    # ── Append to prediction history (local CSV fallback for DB) ─────
    run_date = pd.Timestamp.now().strftime("%Y-%m-%d")
    predicted_rows = results_df[results_df["status"] == "predicted"].copy()
    if not predicted_rows.empty:
        predicted_rows = predicted_rows.rename(columns={"volume": "predicted_volume"})
        predicted_rows["run_date"] = run_date
        predicted_rows["weekly_avg_millions"] = weekly_avg / 1e6
        history_cols = ["run_date", "Date", "day_name", "predicted_volume",
                        "weekly_avg_millions", "pred_tabular", "pred_ts3",
                        "pred_yoy_delta", "pred_anchor", "regime"]
        history_cols = [c for c in history_cols if c in predicted_rows.columns]
        history_path = OUT_DIR / "prediction_history.csv"
        if history_path.exists():
            existing = pd.read_csv(history_path)
            merged = pd.concat([existing, predicted_rows[history_cols]], ignore_index=True)
            merged.drop_duplicates(subset=["run_date", "Date"], keep="last", inplace=True)
        else:
            merged = predicted_rows[history_cols]
        merged.to_csv(history_path, index=False)
        print(f"  Prediction history: {history_path} ({len(merged)} total rows)")

    # ── Feature attributions (top-5 leave-one-out) ───────────────────
    print(f"\n{'=' * 82}")
    print("FEATURE ATTRIBUTIONS (top-5 drivers of this week's forecast)")
    print("=" * 82)
    try:
        attributions_df = attribute_features(predictor, master_df, results_df, raw_tsa_df, weather_df)
        if not attributions_df.empty:
            for _, r in attributions_df.iterrows():
                sign = "+" if r["contribution_passengers"] >= 0 else "−"
                print(f"  {r['feature']:>32}  {sign}{abs(int(r['contribution_passengers'])):>6,}  "
                      f"(rank {int(r['importance_rank'])}, current {r['current_value']:.2f} vs median {r['baseline_value']:.2f})")
            attributions_df.to_csv(OUT_DIR / "feature_attributions.csv", index=False)
        else:
            print(f"  No attributions computed.")
    except Exception as exc:
        print(f"  WARNING: attribution failed (non-fatal): {exc}")

    print(f"\n{'=' * 82}")
    print("FILES SAVED")
    print("=" * 82)
    print(f"  Daily forecast:    {OUT_DIR / 'weekly_forecast.csv'}")
    print(f"  Weekly summary:    {OUT_DIR / 'weekly_summary.csv'}")
    print(f"  Attributions:      {OUT_DIR / 'feature_attributions.csv'}")

    # ── Persist to DB ─────────────────────────────────────────────────
    try:
        import db
        db.write_daily_forecasts(results_df)
        db.write_weekly_summary(summary.iloc[0].to_dict())

        # Consolidated v2 — per-day daily predictions + weekly summary as
        # one canonical predictions table.
        pred_rows: list[dict] = []
        for _, r in results_df.iterrows():
            pred_rows.append({
                "forecast_date":    r.get("Date") or r.get("date"),
                "market_type":      "daily",
                "day_name":         r.get("day_name"),
                "status":           r.get("status"),
                "regime":           r.get("regime"),
                "predicted_volume": r.get("volume"),
                "pred_tabular":     r.get("pred_tabular"),
                "pred_ts3":         r.get("pred_ts3"),
                "pred_yoy_delta":   r.get("pred_yoy_delta"),
                "pred_anchor":      r.get("pred_anchor"),
            })
        s = summary.iloc[0].to_dict()
        if s.get("week_sunday") is not None:
            pred_rows.append({
                "forecast_date":    s.get("week_sunday"),
                "market_type":      "weekly",
                "predicted_volume": s.get("weekly_avg"),
                "sigma":            s.get("weekly_avg_std"),
            })
        if pred_rows:
            db.write_predictions(pred_rows)
    except Exception as exc:
        print(f"[db] write failed (non-fatal): {exc}", file=sys.stderr)


if __name__ == "__main__":
    main()