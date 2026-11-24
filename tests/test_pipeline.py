"""Automated verification checkpoint tests for the 2016-2025 weekly Karnataka PoME pipeline."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyze_and_forecast import (
    TEST_START_DATE,
    TRAIN_END_DATE,
    build_weekly_forecast_features,
)
from src.build_master import (
    START_DATE,
    TRAIN_END_YEAR,
    compute_weekly_weather_features,
)


def test_checkpoint_a_raw_files_and_no_invented_data() -> None:
    """Checkpoint A: 2016-2025 raw CSVs exist with expected schemas & honest gaps."""
    expected_files = {
        ROOT / "data/raw/multiyear/tomato_prices_ka_2016_2025.csv": {"date", "modal_price", "min_price", "max_price"},
        ROOT / "data/raw/multiyear/tomato_quantities_ka_2016_2025.csv": {"date", "quantity"},
        ROOT / "data/raw/multiyear/onion_prices_ka_2016_2025.csv": {"date", "modal_price", "min_price", "max_price"},
        ROOT / "data/raw/multiyear/onion_quantities_ka_2016_2025.csv": {"date", "quantity"},
        ROOT / "data/raw/multiyear/karnataka_state_daily_weather_2016_2025.csv": {"date", "rainfall_mm", "temp_max_c", "temp_min_c"},
        ROOT / "data/raw/multiyear/cpi_tomato_onion_item_2016_2025.csv": {
            "year_month",
            "tomato_cpi_index",
            "tomato_cpi_yoy_pct",
            "onion_cpi_index",
            "onion_cpi_yoy_pct",
        },
    }
    for path, req_cols in expected_files.items():
        assert path.exists() and path.stat().st_size > 0, f"Missing raw file: {path}"
        df = pd.read_csv(path)
        assert req_cols.issubset(df.columns), f"Missing cols in {path}: {req_cols - set(df.columns)}"

    # CEDA never fabricates Nov-Dec 2025 beyond observed API range (2025-10-30),
    # and keeps June-July 2024 missing arrivals un-imputed.
    for p_path in (
        ROOT / "data/raw/multiyear/tomato_prices_ka_2016_2025.csv",
        ROOT / "data/raw/multiyear/onion_prices_ka_2016_2025.csv",
    ):
        pdf = pd.read_csv(p_path)
        assert str(pdf["date"].max()) <= "2025-10-31"
        assert str(pdf["date"].min()) >= START_DATE

    for q_path in (
        ROOT / "data/raw/multiyear/tomato_quantities_ka_2016_2025.csv",
        ROOT / "data/raw/multiyear/onion_quantities_ka_2016_2025.csv",
    ):
        qdf = pd.read_csv(q_path)
        jun_jul = qdf[qdf["date"].astype(str).str.slice(0, 7).isin(["2024-06", "2024-07"])]
        assert len(jun_jul) == 0, f"Unexpected Jun-Jul rows in {q_path}"

    monthly_df = pd.read_csv(ROOT / "data/processed/master_monthly_ka_2016_2025.csv")
    monthly_jun_jul = monthly_df[monthly_df["year_month"].isin(["2024-06", "2024-07"])]
    assert len(monthly_jun_jul) == 4
    assert monthly_jun_jul["quantity_sum"].isna().all()
    assert monthly_jun_jul["quantity_mean"].isna().all()
    assert (monthly_jun_jul["quantity_days"] == 0).all()


def test_checkpoint_b_weekly_alignment_and_zero_leakage() -> None:
    """Checkpoint B: Weekly W-SUN panel, chronological 2016-2024/2025 split, & zero leakage."""
    weekly_df = pd.read_csv(ROOT / "data/processed/master_weekly_ka_2016_2025.csv")
    assert len(weekly_df) == 1028
    assert set(weekly_df["commodity"].unique()) == {"Tomato", "Onion"}
    assert (weekly_df["year_month"] == weekly_df["week_end"].str.slice(0, 7)).all()

    train_sub = weekly_df[weekly_df["split"] == "train"]
    test_sub = weekly_df[weekly_df["split"] == "test"]
    assert (train_sub["week_end"] <= TRAIN_END_DATE).all()
    assert (test_sub["week_end"] >= TEST_START_DATE).all()
    assert len(train_sub) == 940  # 470 weeks x 2 commodities
    assert len(test_sub) == 88    # 44 weeks x 2 commodities

    # Adversarial weather leakage test: mutating 2025 weather must NOT alter 2016-2024 anomalies/z-scores.
    weather_raw = pd.read_csv(ROOT / "data/raw/multiyear/karnataka_state_daily_weather_2016_2025.csv")
    base_w = compute_weekly_weather_features(weather_raw, train_end_year=TRAIN_END_YEAR)
    mutated_w_raw = weather_raw.copy()
    mask_2025 = mutated_w_raw["date"].astype(str).str.startswith("2025-")
    mutated_w_raw.loc[mask_2025, "rainfall_mm"] = 999.0
    mutated_w_raw.loc[mask_2025, "temp_max_c"] = 55.0
    mutated_w = compute_weekly_weather_features(mutated_w_raw, train_end_year=TRAIN_END_YEAR)

    base_train_w = base_w[base_w["year"] <= TRAIN_END_YEAR]
    mut_train_w = mutated_w[mutated_w["year"] <= TRAIN_END_YEAR]
    for col in ("rainfall_anomaly_mm", "rainfall_zscore", "temp_max_anomaly_c", "temp_max_zscore"):
        assert np.allclose(base_train_w[col].to_numpy(), mut_train_w[col].to_numpy(), equal_nan=True)

    # Adversarial forecast feature leakage test: mutating 2025 prices must NOT alter 2016-2024 features
    # or train-only seasonal_woy_price_mean on any row.
    tom = weekly_df[weekly_df["commodity"] == "Tomato"].copy()
    feat_orig = build_weekly_forecast_features(tom, train_end_date=TRAIN_END_DATE)
    tom_mut = tom.copy()
    tom_mut.loc[tom_mut["week_end"] >= TEST_START_DATE, "modal_price_mean"] = 99999.0
    feat_mut = build_weekly_forecast_features(tom_mut, train_end_date=TRAIN_END_DATE)

    assert np.allclose(
        feat_orig["seasonal_woy_price_mean"].to_numpy(),
        feat_mut["seasonal_woy_price_mean"].to_numpy(),
        equal_nan=True,
    )
    train_mask = feat_orig["week_end"] <= TRAIN_END_DATE
    for col in ("price_lag1", "price_roll4_mean", "rain_anom_lag2", "tmax_anom_lag4"):
        assert np.allclose(
            feat_orig.loc[train_mask, col].to_numpy(),
            feat_mut.loc[train_mask, col].to_numpy(),
            equal_nan=True,
        )


def test_checkpoint_c_no_ols_hac_and_valid_outputs() -> None:
    """Checkpoint C: Spearman, Shock-vs-Normal, Model A/B metrics & 4 plots exist (zero OLS/HAC)."""
    outputs_dir = ROOT / "outputs"
    assert not (outputs_dir / "regression_results.csv").exists(), "Obsolete OLS/HAC CSV should not exist"

    req_csvs = (
        outputs_dir / "eda_commodity_comparison.csv",
        outputs_dir / "weather_lag_correlations.csv",
        outputs_dir / "shock_vs_normal_comparison.csv",
        outputs_dir / "forecast_metrics.csv",
        outputs_dir / "forecast_predictions.csv",
        outputs_dir / "feature_importance.csv",
    )
    for csv_path in req_csvs:
        assert csv_path.exists() and csv_path.stat().st_size > 0, f"Missing output CSV: {csv_path}"

    spearman_df = pd.read_csv(outputs_dir / "weather_lag_correlations.csv")
    assert set(spearman_df["lag_weeks"].unique()) == {0, 1, 2, 3, 4, 6, 8}
    assert spearman_df["spearman_rho"].between(-1.0, 1.0).all()
    assert spearman_df["p_value"].between(0.0, 1.0).all()

    shock_df = pd.read_csv(outputs_dir / "shock_vs_normal_comparison.csv")
    assert shock_df["mannwhitney_p"].dropna().between(0.0, 1.0).all()

    metrics_df = pd.read_csv(outputs_dir / "forecast_metrics.csv")
    assert {"Baseline", "Model A (No Weather)", "Model B (+ Weather)"} == set(metrics_df["feature_set"].unique())
    assert {"Naive (Last Week)", "Ridge", "Random Forest", "XGBoost"} == set(metrics_df["model_name"].unique())
    assert metrics_df[["rmse", "mae", "mape_pct"]].notna().all().all()
    assert (metrics_df["test_n"] == 44).all()

    summary = json.loads((outputs_dir / "analysis_summary.json").read_text(encoding="utf-8"))
    for comm in ("Tomato", "Onion"):
        assert summary["best_models_2025"][comm]["beats_naive"] is True

    plots = (
        outputs_dir / "plots/01_price_trends_volatility.png",
        outputs_dir / "plots/02_weather_shocks_and_arrivals.png",
        outputs_dir / "plots/03_cpi_wholesale_comparison.png",
        outputs_dir / "plots/04_forecast_actual_vs_predicted.png",
    )
    for p in plots:
        assert p.exists() and p.stat().st_size > 10_000, f"Missing/empty plot: {p}"
