"""Comparative EDA, OLS/HAC regressions, plots, and Model A vs B forecasting.

Reads ``data/processed/master_daily_ka_2024_25.csv`` and
``data/processed/master_monthly_ka_2024_25.csv`` and writes:
- ``outputs/eda_commodity_comparison.csv``
- ``outputs/regression_results.csv``
- ``outputs/regression_summary.json``
- ``outputs/forecast_metrics.csv``
- ``outputs/forecast_predictions.csv``
- ``outputs/analysis_summary.json``
- ``outputs/plots/*.png`` (4 academic figures)
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import statsmodels.api as sm
from xgboost import XGBRegressor

TRAIN_END_DATE = "2024-12-31"
TEST_START_DATE = "2025-01-01"

MODEL_A_FEATURES: list[str] = [
    "modal_price_lag1",
    "modal_price_lag3",
    "modal_price_lag7",
    "price_roll7_mean_lag1",
    "price_roll14_std_lag1",
    "price_spread_lag1",
    "quantity_lag1",
    "quantity_reported_lag1",
    "cpi_karnataka_general",
    "cpi_national_vegetables",
]

WEATHER_LAG_FEATURES: list[str] = [
    "rainfall_mm_lag1",
    "rainfall_7d_sum_lag1",
    "rainfall_anomaly_mm_lag1",
    "temp_max_anomaly_c_lag1",
    "temp_min_anomaly_c_lag1",
    "temp_range_c_lag1",
]

MODEL_B_FEATURES: list[str] = MODEL_A_FEATURES + WEATHER_LAG_FEATURES

COLOR_TOMATO = "#9a3412"
COLOR_ONION = "#335c67"
COLOR_GREEN = "#2d6a4f"
COLOR_SLATE = "#475569"
COLOR_AMBER = "#b45309"


def configure_academic_plots() -> None:
    """Apply calm, restrained styling suited to an economics report."""
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#cbd5e1",
            "axes.labelcolor": "#1f2937",
            "text.color": "#1f2937",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "grid.color": "#e2e8f0",
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "axes.grid": True,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "legend.frameon": True,
            "legend.facecolor": "#ffffff",
            "legend.edgecolor": "#d1d5db",
        }
    )


def build_eda_comparison(daily_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize perishable Tomato vs storable Onion volatility & arrivals."""
    rows: list[dict[str, Any]] = []
    for comm in ("Tomato", "Onion"):
        grp = daily_df[daily_df["commodity"] == comm]
        mp = grp["modal_price"].dropna()
        qt = grp["quantity"].dropna()
        ret = grp["price_pct_change"].dropna()
        rows.append(
            {
                "commodity": comm,
                "storage_profile": "Perishable" if comm == "Tomato" else "Semi-storable",
                "price_days_observed": int(mp.count()),
                "quantity_days_observed": int(qt.count()),
                "modal_price_mean": round(float(mp.mean()), 2),
                "modal_price_median": round(float(mp.median()), 2),
                "modal_price_std": round(float(mp.std(ddof=1)), 2),
                "modal_price_cv_pct": round(float((mp.std(ddof=1) / mp.mean()) * 100.0), 2),
                "modal_price_min": round(float(mp.min()), 2),
                "modal_price_max": round(float(mp.max()), 2),
                "price_spread_mean": round(float(grp["price_spread"].mean()), 2),
                "volatility_14d_cv_mean_pct": round(float(grp["volatility_14d_cv"].mean()), 2),
                "volatility_30d_cv_mean_pct": round(float(grp["volatility_30d_cv"].mean()), 2),
                "daily_return_std_pct": round(float(ret.std(ddof=1)), 2),
                "quantity_mean_10m": round(float(qt.mean()), 2),
                "quantity_total_10m": round(float(qt.sum()), 2),
            }
        )
    return pd.DataFrame(rows)


def run_ols_hac_regressions(daily_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run OLS with Newey-West HAC (maxlags=7) standard errors per commodity.

    Explicitly reports statistical associations only — not causal proof.
    """
    records: list[dict[str, Any]] = []
    summary_meta: dict[str, Any] = {
        "disclaimer": "Observational OLS/HAC (Newey-West, maxlags=7) associations only — not causal proof.",
        "models": {},
    }

    specs = [
        (
            "spec1_full12m_log_price",
            "log_modal_price",
            [
                "lag1_log_price",
                "rainfall_anomaly_mm",
                "rainfall_7d_sum",
                "temp_max_anomaly_c",
                "cpi_karnataka_general",
                "cpi_national_vegetables",
            ],
            "All 12 months (excludes arrival quantities)",
        ),
        (
            "spec2_10m_with_arrivals",
            "log_modal_price",
            [
                "lag1_log_price",
                "log1p_quantity",
                "rainfall_anomaly_mm",
                "rainfall_7d_sum",
                "temp_max_anomaly_c",
                "cpi_karnataka_general",
                "cpi_national_vegetables",
            ],
            "Complete-case 10 months with reported arrivals (excludes Jun-Jul 2024)",
        ),
        (
            "spec3_daily_return",
            "price_pct_change",
            [
                "rainfall_anomaly_mm",
                "temp_max_anomaly_c",
                "cpi_karnataka_general_yoy_pct",
            ],
            "Trading-day percentage returns vs weather anomalies & YoY inflation",
        ),
    ]

    for comm in ("Tomato", "Onion"):
        sub = daily_df[daily_df["commodity"] == comm].sort_values("date").copy()
        sub["lag1_log_price"] = sub["log_modal_price"].shift(1)
        summary_meta["models"][comm] = {}

        for spec_name, target_col, predictors, scope_desc in specs:
            cols = [target_col] + predictors
            reg_df = sub[cols].dropna().copy()
            X = sm.add_constant(reg_df[predictors], has_constant="add")
            y = reg_df[target_col]
            fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 7})
            conf = fit.conf_int()

            summary_meta["models"][comm][spec_name] = {
                "target": target_col,
                "scope": scope_desc,
                "n_obs": int(fit.nobs),
                "r_squared": round(float(fit.rsquared), 4),
                "adj_r_squared": round(float(fit.rsquared_adj), 4),
            }

            for term in fit.params.index:
                records.append(
                    {
                        "commodity": comm,
                        "spec": spec_name,
                        "target": target_col,
                        "scope": scope_desc,
                        "term": term,
                        "coef": float(fit.params[term]),
                        "hac_se": float(fit.bse[term]),
                        "t_stat": float(fit.tvalues[term]),
                        "p_value": float(fit.pvalues[term]),
                        "ci_low": float(conf.loc[term, 0]),
                        "ci_high": float(conf.loc[term, 1]),
                        "n_obs": int(fit.nobs),
                        "r_squared": float(fit.rsquared),
                        "adj_r_squared": float(fit.rsquared_adj),
                        "note": "Observational OLS/HAC statistical association only — not causal proof.",
                    }
                )

    return pd.DataFrame(records), summary_meta


def build_forecast_features(comm_df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly backward-looking lagged predictors for day-t forecasting.

    Every predictor for date ``t`` uses only information strictly prior to ``t``
    (``shift(>=1)``) or monthly CPI mapped by ``year_month``.
    """
    df = comm_df.sort_values("date", kind="mergesort").reset_index(drop=True).copy()

    df["modal_price_lag1"] = df["modal_price"].shift(1)
    df["modal_price_lag3"] = df["modal_price"].shift(3)
    df["modal_price_lag7"] = df["modal_price"].shift(7)
    df["price_roll7_mean_lag1"] = df["modal_price"].shift(1).rolling(7, min_periods=2).mean()
    df["price_roll14_std_lag1"] = df["modal_price"].shift(1).rolling(14, min_periods=4).std(ddof=1)
    df["price_spread_lag1"] = df["price_spread"].shift(1)
    df["quantity_lag1"] = df["quantity"].shift(1)
    df["quantity_reported_lag1"] = df["quantity"].shift(1).notna().astype(float)

    # Prior observed actual price strictly < t (used solely for Naive persistence baseline).
    df["naive_last_observed_price"] = df["modal_price"].shift(1).ffill()

    df["rainfall_mm_lag1"] = df["rainfall_mm"].shift(1)
    df["rainfall_7d_sum_lag1"] = df["rainfall_7d_sum"].shift(1)
    df["rainfall_anomaly_mm_lag1"] = df["rainfall_anomaly_mm"].shift(1)
    df["temp_max_anomaly_c_lag1"] = df["temp_max_anomaly_c"].shift(1)
    df["temp_min_anomaly_c_lag1"] = df["temp_min_anomaly_c"].shift(1)
    df["temp_range_c_lag1"] = df["temp_range_c"].shift(1)
    return df


def _calc_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100.0)
    return {"mae": mae, "rmse": rmse, "mape_pct": mape}


def evaluate_forecast_models(
    daily_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Evaluate Model A vs Model B across strict chronological train/test splits."""
    metric_rows: list[dict[str, Any]] = []
    pred_frames: list[pd.DataFrame] = []
    comparison_notes: dict[str, Any] = {}

    for comm in ("Tomato", "Onion"):
        feat_df = build_forecast_features(daily_df[daily_df["commodity"] == comm])
        obs = feat_df[
            feat_df["modal_price"].notna() & feat_df["naive_last_observed_price"].notna()
        ].copy()

        train_df = obs[obs["date"] <= TRAIN_END_DATE].copy()
        test_df = obs[obs["date"] >= TEST_START_DATE].copy()

        assert train_df["date"].max() <= TRAIN_END_DATE
        assert test_df["date"].min() >= TEST_START_DATE

        y_train = train_df["modal_price"].to_numpy(dtype=float)
        y_test = test_df["modal_price"].to_numpy(dtype=float)
        naive_pred = test_df["naive_last_observed_price"].to_numpy(dtype=float)

        def _make_estimators() -> dict[str, Any]:
            return {
                "Naive (Last Observed)": None,
                "Ridge Regression": Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("reg", Ridge(alpha=10.0)),
                    ]
                ),
                "Random Forest": Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "reg",
                            RandomForestRegressor(
                                n_estimators=200,
                                max_depth=8,
                                min_samples_leaf=3,
                                random_state=42,
                            ),
                        ),
                    ]
                ),
                "XGBoost": XGBRegressor(
                    n_estimators=200,
                    max_depth=4,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    random_state=42,
                    verbosity=0,
                ),
            }

        pred_table = test_df[["date", "commodity", "modal_price"]].rename(
            columns={"modal_price": "actual_modal_price"}
        )
        pred_table["naive_pred"] = naive_pred

        comm_metrics: dict[tuple[str, str], dict[str, float]] = {}

        for fset_name, fcols in (
            ("Model A (No Weather)", MODEL_A_FEATURES),
            ("Model B (+ Weather)", MODEL_B_FEATURES),
        ):
            X_train = train_df[fcols]
            X_test = test_df[fcols]
            estimators = _make_estimators()

            for model_name, est in estimators.items():
                if est is None:
                    preds = naive_pred
                else:
                    est.fit(X_train, y_train)
                    preds = est.predict(X_test)

                scores = _calc_metrics(y_test, preds)
                comm_metrics[(model_name, fset_name)] = scores
                metric_rows.append(
                    {
                        "commodity": comm,
                        "feature_set": fset_name,
                        "model": model_name,
                        "n_train": len(train_df),
                        "n_test": len(test_df),
                        "train_range": f"{train_df['date'].min()} .. {train_df['date'].max()}",
                        "test_range": f"{test_df['date'].min()} .. {test_df['date'].max()}",
                        "mae": round(scores["mae"], 3),
                        "rmse": round(scores["rmse"], 3),
                        "mape_pct": round(scores["mape_pct"], 3),
                    }
                )

                if est is not None:
                    slug = model_name.lower().replace(" ", "_")
                    tag = "model_a" if "Model A" in fset_name else "model_b"
                    pred_table[f"{slug}_{tag}"] = np.round(preds, 2)

        pred_frames.append(pred_table)

        deltas: dict[str, Any] = {}
        for model_name in ("Ridge Regression", "Random Forest", "XGBoost"):
            ma = comm_metrics[(model_name, "Model A (No Weather)")]
            mb = comm_metrics[(model_name, "Model B (+ Weather)")]
            deltas[model_name] = {
                "mae_delta_B_minus_A": round(mb["mae"] - ma["mae"], 3),
                "rmse_delta_B_minus_A": round(mb["rmse"] - ma["rmse"], 3),
                "weather_improved_mae": bool(mb["mae"] < ma["mae"]),
                "weather_improved_rmse": bool(mb["rmse"] < ma["rmse"]),
            }
        comparison_notes[comm] = deltas

    metrics_df = pd.DataFrame(metric_rows)
    preds_df = pd.concat(pred_frames, ignore_index=True)
    return metrics_df, preds_df, comparison_notes


def generate_plots(
    daily_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    plots_dir: Path,
) -> None:
    """Create 4 clean, high-contrast academic charts under outputs/plots/."""
    configure_academic_plots()
    plots_dir.mkdir(parents=True, exist_ok=True)

    tom = daily_df[daily_df["commodity"] == "Tomato"].copy()
    oni = daily_df[daily_df["commodity"] == "Onion"].copy()
    tom["dt"] = pd.to_datetime(tom["date"])
    oni["dt"] = pd.to_datetime(oni["date"])

    # 1. Price trends & 30-day rolling volatility
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.6), sharex=True)
    ax1.plot(tom.loc[tom["modal_price"].notna(), "dt"], tom.loc[tom["modal_price"].notna(), "modal_price"], color=COLOR_TOMATO, lw=1.6, label="Tomato (Perishable)")
    ax1.plot(oni.loc[oni["modal_price"].notna(), "dt"], oni.loc[oni["modal_price"].notna(), "modal_price"], color=COLOR_ONION, lw=1.6, label="Onion (Semi-storable)")
    ax1.set_title("Karnataka Daily Wholesale Modal Price (FY 2024-25)", pad=28)
    ax1.set_ylabel("INR / Quintal")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.5)

    ax2.plot(tom["dt"], tom["volatility_30d_cv"], color=COLOR_TOMATO, lw=1.6, label="Tomato 30d Rolling CV (%)")
    ax2.plot(oni["dt"], oni["volatility_30d_cv"], color=COLOR_ONION, lw=1.6, label="Onion 30d Rolling CV (%)")
    ax2.set_title("30-Day Rolling Coefficient of Variation (CV %)", pad=28)
    ax2.set_ylabel("CV (%)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.5)
    fig.subplots_adjust(hspace=0.42)
    fig.savefig(plots_dir / "01_price_trends_volatility.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 2. Weather shocks & market arrivals (shading Jun-Jul 2024 gap)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.6), sharex=True)
    ax1.bar(tom["dt"], tom["rainfall_mm"], color="#93c5fd", width=1.0, label="Daily State Mean Rainfall (mm)")
    ax1_r = ax1.twinx()
    ax1_r.plot(tom["dt"], tom["temp_max_anomaly_c"], color=COLOR_AMBER, lw=1.2, alpha=0.85, label="Tmax Anomaly vs 30d Baseline (°C)")
    ax1_r.axhline(0.0, color=COLOR_SLATE, lw=0.8, ls="--")
    ax1.set_title("Karnataka Daily Rainfall and Maximum Temperature Anomaly", pad=28)
    ax1.set_ylabel("Rainfall (mm)")
    ax1_r.set_ylabel("Tmax Anomaly (°C)")
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax1_r.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.5)

    ax2.axvspan(pd.Timestamp("2024-06-01"), pd.Timestamp("2024-07-31"), color="#e2e8f0", alpha=0.75, label="Jun-Jul 2024: CEDA arrivals unavailable (NaN)")
    ax2.plot(tom.loc[tom["quantity"].notna(), "dt"], tom.loc[tom["quantity"].notna(), "quantity"], color=COLOR_TOMATO, lw=1.3, label="Tomato Arrivals (Tonnes)")
    ax2.plot(oni.loc[oni["quantity"].notna(), "dt"], oni.loc[oni["quantity"].notna(), "quantity"], color=COLOR_ONION, lw=1.3, label="Onion Arrivals (Tonnes)")
    ax2.set_title("Daily Wholesale Arrivals (Reported Days Only; Missing Jun-Jul Not Imputed)", pad=28)
    ax2.set_ylabel("Quantity (Tonnes)")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3, fontsize=8.5)
    fig.subplots_adjust(hspace=0.42)
    fig.savefig(plots_dir / "02_weather_shocks_and_arrivals.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Monthly CPI (Base 2012=100, Tomato & Onion items) vs Monthly Wholesale Price
    m_tom = monthly_df[monthly_df["commodity"] == "Tomato"].sort_values("year_month")
    m_oni = monthly_df[monthly_df["commodity"] == "Onion"].sort_values("year_month")
    cpi_item_path = plots_dir.parent.parent / "data" / "raw" / "cpi" / "cpi_tomato_onion_item_2024_25.csv"
    cpi_items = pd.read_csv(cpi_item_path).sort_values("year_month")
    x_labels = m_tom["year_month"].tolist()
    x_idx = np.arange(len(x_labels))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 7.6), sharex=True)
    ax1.plot(x_idx, cpi_items["tomato_cpi_index"], color=COLOR_TOMATO, lw=2.0, marker="o", ms=4, label="Tomato CPI (Base 2012=100)")
    ax1.plot(x_idx, cpi_items["onion_cpi_index"], color=COLOR_ONION, lw=2.0, marker="s", ms=4, label="Onion CPI (Base 2012=100)")
    ax1.set_title("Official MoSPI Item-Level CPI: Tomato & Onion (Base 2012=100, All-India Combined)", pad=28)
    ax1.set_ylabel("CPI Index (2012=100)")
    ax1.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.5)

    ax2.plot(x_idx, m_tom["modal_price_mean"], color=COLOR_TOMATO, lw=1.8, marker="o", ms=4, label="Tomato Wholesale Mean (INR/qtl)")
    ax2.plot(x_idx, m_oni["modal_price_mean"], color=COLOR_ONION, lw=1.8, marker="s", ms=4, label="Onion Wholesale Mean (INR/qtl)")
    ax2.set_title("Karnataka Monthly Average Wholesale Mandi Prices (Separate Scale from CPI)", pad=28)
    ax2.set_ylabel("INR / Quintal")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(x_labels, rotation=35, ha="right")
    ax2.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.5)
    fig.subplots_adjust(hspace=0.45)
    fig.savefig(plots_dir / "03_cpi_wholesale_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 4. Chronological Test Set Actual vs Predicted (Ridge & XGBoost)
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 7.6), sharex=True)
    for ax, comm, color in zip(axes, ("Tomato", "Onion"), (COLOR_TOMATO, COLOR_ONION)):
        sub = preds_df[preds_df["commodity"] == comm].copy()
        sub["dt"] = pd.to_datetime(sub["date"])
        ax.plot(sub["dt"], sub["actual_modal_price"], color="#111827", lw=1.8, label="Actual Modal Price")
        ax.plot(sub["dt"], sub["ridge_regression_model_a"], color=COLOR_GREEN, lw=1.4, ls="--", label="Ridge (Model A: No Weather)")
        ax.plot(sub["dt"], sub["ridge_regression_model_b"], color=COLOR_ONION, lw=1.4, ls=":", label="Ridge (Model B: + Weather)")
        ax.plot(sub["dt"], sub["xgboost_model_b"], color=color, lw=1.3, alpha=0.85, label="XGBoost (Model B: + Weather)")
        ax.set_title(f"{comm} Test Forecast Comparison (Jan - Mar 2025, Strict Chronological Split)", pad=38)
        ax.set_ylabel("INR / Quintal")
        ax.legend(loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=2, fontsize=8.5)
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    fig.subplots_adjust(hspace=0.48)
    fig.savefig(plots_dir / "04_forecast_actual_vs_predicted.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    workspace_root = Path(__file__).resolve().parent.parent
    processed_dir = workspace_root / "data" / "processed"
    outputs_dir = workspace_root / "outputs"
    plots_dir = outputs_dir / "plots"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    daily_df = pd.read_csv(processed_dir / "master_daily_ka_2024_25.csv")
    monthly_df = pd.read_csv(processed_dir / "master_monthly_ka_2024_25.csv")

    eda_df = build_eda_comparison(daily_df)
    eda_df.to_csv(outputs_dir / "eda_commodity_comparison.csv", index=False)

    reg_df, reg_meta = run_ols_hac_regressions(daily_df)
    reg_df.to_csv(outputs_dir / "regression_results.csv", index=False)
    (outputs_dir / "regression_summary.json").write_text(
        json.dumps(reg_meta, indent=2), encoding="utf-8"
    )

    metrics_df, preds_df, weather_deltas = evaluate_forecast_models(daily_df)
    metrics_df.to_csv(outputs_dir / "forecast_metrics.csv", index=False)
    preds_df.to_csv(outputs_dir / "forecast_predictions.csv", index=False)

    analysis_summary = {
        "train_end_date": TRAIN_END_DATE,
        "test_start_date": TEST_START_DATE,
        "model_a_features": MODEL_A_FEATURES,
        "model_b_features": MODEL_B_FEATURES,
        "weather_delta_B_minus_A": weather_deltas,
        "disclaimer": reg_meta["disclaimer"],
    }
    (outputs_dir / "analysis_summary.json").write_text(
        json.dumps(analysis_summary, indent=2), encoding="utf-8"
    )

    generate_plots(daily_df, monthly_df, preds_df, plots_dir)

    print("=== EDA Comparison (Tomato vs Onion) ===")
    print(eda_df.to_string(index=False))

    print("\n=== OLS/HAC (Newey-West maxlags=7) Summary ===")
    print(reg_meta["disclaimer"])
    for comm in ("Tomato", "Onion"):
        sub_reg = reg_df[(reg_df["commodity"] == comm) & (reg_df["term"] != "const")]
        print(f"\n-- {comm} --")
        print(
            sub_reg[
                ["spec", "term", "coef", "hac_se", "p_value", "n_obs", "r_squared"]
            ].to_string(index=False)
        )

    print("\n=== Chronological Forecast Evaluation (Jan-Mar 2025 Test) ===")
    print(metrics_df.to_string(index=False))
    print("\nWeather Delta (Model B - Model A):")
    print(json.dumps(weather_deltas, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

