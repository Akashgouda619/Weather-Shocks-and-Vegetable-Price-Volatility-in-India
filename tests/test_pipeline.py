"""Automated verification checkpoint tests for the Karnataka PoME pipeline."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.analyze_and_forecast import TEST_START_DATE, TRAIN_END_DATE, build_forecast_features
from src.build_master import (
    START_DATE,
    END_DATE,
    compute_commodity_daily_features,
    compute_weather_features,
)


def test_checkpoint_a_raw_files_and_no_invented_arrivals() -> None:
    """Checkpoint A: Raw files exist with expected schemas & Jun-Jul arrivals stay NaN."""
    expected_files = {
        ROOT / "data/raw/ceda/tomato_prices_ka_2024_25.csv": {"date", "modal_price", "min_price", "max_price"},
        ROOT / "data/raw/ceda/tomato_quantities_ka_2024_25.csv": {"date", "quantity"},
        ROOT / "data/raw/ceda/onion_prices_ka_2024_25.csv": {"date", "modal_price", "min_price", "max_price"},
        ROOT / "data/raw/ceda/onion_quantities_ka_2024_25.csv": {"date", "quantity"},
        ROOT / "data/raw/weather/karnataka_state_daily_weather_2024_25.csv": {"date", "rainfall_mm", "temp_max_c", "temp_min_c"},
        ROOT / "data/raw/cpi/cpi_monthly_summary_2024_25.csv": {
            "year_month",
            "national_cpi_general",
            "national_cpi_cfpi",
            "national_cpi_vegetables",
            "karnataka_cpi_general",
            "karnataka_cpi_vegetables",
        },
    }
    for path, req_cols in expected_files.items():
        assert path.exists() and path.stat().st_size > 0, f"Missing raw file: {path}"
        df = pd.read_csv(path)
        assert req_cols.issubset(df.columns), f"Missing cols in {path}: {req_cols - set(df.columns)}"

    for q_path in (
        ROOT / "data/raw/ceda/tomato_quantities_ka_2024_25.csv",
        ROOT / "data/raw/ceda/onion_quantities_ka_2024_25.csv",
    ):
        qdf = pd.read_csv(q_path)
        jun_jul = qdf[qdf["date"].astype(str).str.slice(0, 7).isin(["2024-06", "2024-07"])]
        assert len(jun_jul) == 0, f"Unexpected Jun-Jul rows in {q_path}"

    daily_df = pd.read_csv(ROOT / "data/processed/master_daily_ka_2024_25.csv")
    daily_jun_jul = daily_df[daily_df["year_month"].isin(["2024-06", "2024-07"])]
    assert int(daily_jun_jul["quantity"].notna().sum()) == 0

    monthly_df = pd.read_csv(ROOT / "data/processed/master_monthly_ka_2024_25.csv")
    monthly_jun_jul = monthly_df[monthly_df["year_month"].isin(["2024-06", "2024-07"])]
    assert len(monthly_jun_jul) == 4
    assert monthly_jun_jul["quantity_sum"].isna().all()
    assert monthly_jun_jul["quantity_mean"].isna().all()
    assert (monthly_jun_jul["quantity_days"] == 0).all()


def test_checkpoint_b_date_alignment_and_zero_leakage() -> None:
    """Checkpoint B: Chronological split & strict causal zero-leakage checks."""
    daily_df = pd.read_csv(ROOT / "data/processed/master_daily_ka_2024_25.csv")
    assert len(daily_df) == 730
    assert (daily_df["year_month"] == daily_df["date"].str.slice(0, 7)).all()

    metrics_df = pd.read_csv(ROOT / "data/processed/master_daily_ka_2024_25.csv")
    assert metrics_df["date"].min() == START_DATE and metrics_df["date"].max() == END_DATE

    fmetrics = pd.read_csv(ROOT / "outputs/forecast_metrics.csv")
    for _, row in fmetrics.iterrows():
        tr_end = str(row["train_range"]).split("..")[1].strip()
        te_start = str(row["test_range"]).split("..")[0].strip()
        assert tr_end <= TRAIN_END_DATE < TEST_START_DATE <= te_start

    # Perturbation test 1: alter test-period weather and confirm train features are identical
    weather_raw = pd.read_csv(ROOT / "data/raw/weather/karnataka_state_daily_weather_2024_25.csv")
    w_orig = compute_weather_features(weather_raw)
    w_mod = weather_raw.copy()
    mask_test_w = w_mod["date"] >= TEST_START_DATE
    w_mod.loc[mask_test_w, "rainfall_mm"] += 150.0
    w_mod.loc[mask_test_w, "temp_max_c"] -= 15.0
    w_pert = compute_weather_features(w_mod)

    train_mask = w_orig["date"] <= TRAIN_END_DATE
    for col in (
        "rainfall_30d_baseline",
        "rainfall_anomaly_mm",
        "rainfall_7d_sum",
        "temp_max_30d_baseline",
        "temp_max_anomaly_c",
        "temp_min_anomaly_c",
        "temp_range_c",
    ):
        pd.testing.assert_series_equal(w_orig.loc[train_mask, col], w_pert.loc[train_mask, col])

    # Perturbation test 2: alter test-period prices/quantities & check causal train lags/volatility
    cal = pd.DataFrame(
        {
            "date": pd.date_range(START_DATE, END_DATE, freq="D").strftime("%Y-%m-%d"),
        }
    )
    cal["year_month"] = cal["date"].str.slice(0, 7)
    tp = pd.read_csv(ROOT / "data/raw/ceda/tomato_prices_ka_2024_25.csv")
    tq = pd.read_csv(ROOT / "data/raw/ceda/tomato_quantities_ka_2024_25.csv")

    f_orig = compute_commodity_daily_features(cal, tp, tq, "Tomato").merge(w_orig, on="date", how="left")
    ff_orig = build_forecast_features(f_orig)

    tp_mod = tp.copy()
    tp_mod.loc[tp_mod["date"] >= TEST_START_DATE, ["modal_price", "min_price", "max_price"]] *= 10.0
    tq_mod = tq.copy()
    tq_mod.loc[tq_mod["date"] >= TEST_START_DATE, "quantity"] *= 10.0
    f_pert = compute_commodity_daily_features(cal, tp_mod, tq_mod, "Tomato").merge(w_orig, on="date", how="left")
    ff_pert = build_forecast_features(f_pert)

    tr_mask_f = ff_orig["date"] <= TRAIN_END_DATE
    for col in (
        "price_spread",
        "price_pct_change",
        "volatility_14d_std",
        "volatility_14d_cv",
        "volatility_30d_std",
        "volatility_30d_cv",
        "modal_price_lag1",
        "modal_price_lag3",
        "modal_price_lag7",
        "price_roll7_mean_lag1",
        "price_roll14_std_lag1",
        "quantity_lag1",
    ):
        pd.testing.assert_series_equal(ff_orig.loc[tr_mask_f, col], ff_pert.loc[tr_mask_f, col])


def test_checkpoint_c_derived_metrics_math() -> None:
    """Checkpoint C: Exact math spot checks for spread, volatility, anomalies, returns & CPI."""
    daily_df = pd.read_csv(ROOT / "data/processed/master_daily_ka_2024_25.csv")
    tom = daily_df[daily_df["commodity"] == "Tomato"].sort_values("date").reset_index(drop=True)

    # Price spread
    valid_spread = tom[tom["max_price"].notna() & tom["min_price"].notna()]
    np.testing.assert_allclose(
        valid_spread["price_spread"],
        valid_spread["max_price"] - valid_spread["min_price"],
        rtol=1e-9,
        atol=1e-9,
    )

    # 14-day rolling std and CV at sample indices after burn-in (e.g. idx 40, 120, 260)
    for idx in (40, 120, 260):
        win = tom.loc[idx - 13 : idx, "modal_price"].dropna()
        expected_std = float(win.std(ddof=1))
        expected_cv = (expected_std / float(win.mean())) * 100.0
        assert tom.loc[idx, "volatility_14d_std"] == pytest.approx(expected_std, rel=1e-9)
        assert tom.loc[idx, "volatility_14d_cv"] == pytest.approx(expected_cv, rel=1e-9)

        # Weather trailing 30-day baseline & anomaly: mean(t-30 : t-1)
        rain_base = float(tom.loc[idx - 30 : idx - 1, "rainfall_mm"].mean())
        tmax_base = float(tom.loc[idx - 30 : idx - 1, "temp_max_c"].mean())
        assert tom.loc[idx, "rainfall_anomaly_mm"] == pytest.approx(
            float(tom.loc[idx, "rainfall_mm"]) - rain_base, rel=1e-9, abs=1e-9
        )
        assert tom.loc[idx, "temp_max_anomaly_c"] == pytest.approx(
            float(tom.loc[idx, "temp_max_c"]) - tmax_base, rel=1e-9, abs=1e-9
        )

    # Daily percentage return across consecutive observed trading days
    obs_tom = tom[tom["modal_price"].notna()].reset_index(drop=True)
    for k in (1, 10, 50, 200):
        expected_ret = (obs_tom.loc[k, "modal_price"] / obs_tom.loc[k - 1, "modal_price"] - 1.0) * 100.0
        assert obs_tom.loc[k, "price_pct_change"] == pytest.approx(expected_ret, rel=1e-9)

    # Monthly CPI mapping exact match
    cpi_raw = pd.read_csv(ROOT / "data/raw/cpi/cpi_monthly_summary_2024_25.csv")
    merged = tom[["year_month", "cpi_karnataka_general", "cpi_national_vegetables"]].drop_duplicates().merge(
        cpi_raw[["year_month", "karnataka_cpi_general", "national_cpi_vegetables"]],
        on="year_month",
    )
    assert len(merged) == 12
    np.testing.assert_allclose(merged["cpi_karnataka_general"], merged["karnataka_cpi_general"])
    np.testing.assert_allclose(merged["cpi_national_vegetables"], merged["national_cpi_vegetables"])


def test_checkpoint_d_model_evaluation_and_regressions() -> None:
    """Checkpoint D: Finite evaluation metrics for Model A & Model B and valid regression/plot outputs."""
    metrics_df = pd.read_csv(ROOT / "outputs/forecast_metrics.csv")
    preds_df = pd.read_csv(ROOT / "outputs/forecast_predictions.csv")
    reg_df = pd.read_csv(ROOT / "outputs/regression_results.csv")
    eda_df = pd.read_csv(ROOT / "outputs/eda_commodity_comparison.csv")

    assert len(eda_df) == 2
    assert set(metrics_df["commodity"].unique()) == {"Tomato", "Onion"}
    assert set(metrics_df["feature_set"].unique()) == {"Model A (No Weather)", "Model B (+ Weather)"}
    expected_models = {"Naive (Last Observed)", "Ridge Regression", "Random Forest", "XGBoost"}
    assert set(metrics_df["model"].unique()) == expected_models
    assert len(metrics_df) == 16

    for col in ("mae", "rmse", "mape_pct"):
        vals = metrics_df[col].to_numpy(dtype=float)
        assert np.isfinite(vals).all()
        assert (vals > 0).all()

    pred_cols = [
        "actual_modal_price",
        "naive_pred",
        "ridge_regression_model_a",
        "ridge_regression_model_b",
        "random_forest_model_a",
        "random_forest_model_b",
        "xgboost_model_a",
        "xgboost_model_b",
    ]
    for col in pred_cols:
        assert col in preds_df.columns
        assert preds_df[col].notna().all()

    assert len(reg_df) > 0
    assert np.isfinite(reg_df["coef"]).all()
    assert np.isfinite(reg_df["hac_se"]).all()

    for plot_name in (
        "01_price_trends_volatility.png",
        "02_weather_shocks_and_arrivals.png",
        "03_cpi_wholesale_comparison.png",
        "04_forecast_actual_vs_predicted.png",
    ):
        p = ROOT / "outputs/plots" / plot_name
        assert p.exists() and p.stat().st_size > 1000

