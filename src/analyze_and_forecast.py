"""Weekly EDA, Spearman weather-lag analysis, shock comparison, and ML forecasting (2016-2025).

Replaces OLS/HAC regressions with three transparent, assumption-light methods:
1. Lagged Spearman rank correlations (0 to 8 weeks) linking rainfall/temperature
   anomalies to wholesale prices, volatility, and arrivals.
2. Weather-shock vs. normal-week price & volatility comparisons with Mann-Whitney U
   tests looking 2-4 weeks ahead.
3. Chronological weekly ML forecasting (Train: 2016-2024, Test: available 2025)
   comparing Naive persistence, Ridge Regression, Random Forest, and XGBoost across
   Model A (No Weather) and Model B (+ Weather), plus tree feature importance.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

TRAIN_END_DATE = "2024-12-31"
TEST_START_DATE = "2025-01-01"

PALETTE = {
    "Tomato": "#9a3412",
    "Onion": "#335c67",
    "Rain": "#2d6a4f",
    "Accent": "#475569",
    "Warn": "#b45309",
    "Muted": "#64748b",
}

NO_WEATHER_FEATURES = [
    "price_lag1",
    "price_lag2",
    "price_lag3",
    "price_lag4",
    "price_lag8",
    "price_roll4_mean",
    "price_roll4_std",
    "price_roll8_mean",
    "price_mom_1w",
    "price_pct_1w",
    "qty_lag1",
    "qty_lag2",
    "qty_roll4_mean",
    "spread_pct_lag1",
    "seasonal_woy_price_mean",
    "woy_sin",
    "woy_cos",
]

WEATHER_FEATURES = [
    "rain_anom_lag1",
    "rain_anom_lag2",
    "rain_anom_lag3",
    "rain_anom_lag4",
    "rain_z_lag1",
    "rain_z_lag2",
    "rain_z_lag4",
    "rain_4w_sum_lag1",
    "tmax_anom_lag1",
    "tmax_anom_lag2",
    "tmax_anom_lag3",
    "tmax_anom_lag4",
    "tmax_z_lag1",
    "tmax_z_lag2",
    "rainy_days_lag1",
    "rainy_days_lag2",
    "shock_flag_lag1",
    "shock_flag_lag2",
    "shock_count_4w_lag1",
]


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#d1d5db",
            "axes.grid": True,
            "grid.color": "#e5e7eb",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
        }
    )


def _safe_float(val: Any) -> float | None:
    if val is None:
        return None
    fval = float(val)
    return round(fval, 4) if math.isfinite(fval) else None


def _compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    nonzero = np.abs(y_true) > 1e-8
    mape = (
        float(np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero])) * 100.0)
        if np.any(nonzero)
        else float("nan")
    )
    r2 = float(r2_score(y_true, y_pred)) if len(y_true) > 1 and np.std(y_true) > 1e-8 else float("nan")
    return {
        "rmse": round(rmse, 3),
        "mae": round(mae, 3),
        "mape_pct": round(mape, 3),
        "r2": round(r2, 4),
    }


def build_eda_comparison(weekly_df: pd.DataFrame) -> pd.DataFrame:
    """Compute descriptive statistics comparing Tomato vs Onion across 2016-2025 weeks."""
    rows: list[dict[str, Any]] = []
    for comm in ("Tomato", "Onion"):
        sub = weekly_df[weekly_df["commodity"] == comm].copy()
        prices = sub["modal_price_mean"].dropna()
        mean_p = float(prices.mean())
        std_p = float(prices.std(ddof=1))
        cv_p = (std_p / mean_p) * 100.0 if mean_p > 0 else float("nan")
        rows.append(
            {
                "commodity": comm,
                "total_weeks": int(len(sub)),
                "train_weeks": int((sub["split"] == "train").sum()),
                "test_weeks": int((sub["split"] == "test").sum()),
                "observed_price_weeks": int(prices.count()),
                "observed_qty_weeks": int(sub["quantity_sum"].notna().sum()),
                "mean_modal_price": round(mean_p, 2),
                "median_modal_price": round(float(prices.median()), 2),
                "std_modal_price": round(std_p, 2),
                "overall_cv_pct": round(cv_p, 2),
                "min_weekly_price": round(float(prices.min()), 2),
                "max_weekly_price": round(float(prices.max()), 2),
                "mean_4w_rolling_cv_pct": round(float(sub["volatility_4w_cv"].mean()), 2),
                "mean_weekly_arrival_qty": round(float(sub["quantity_sum"].mean()), 1),
                "mean_cpi_index": round(float(sub["commodity_cpi_index"].mean()), 2),
                "mean_cpi_yoy_pct": round(float(sub["commodity_cpi_yoy_pct"].mean()), 2),
                "shock_weeks": int(sub["weather_shock_flag"].sum()),
            }
        )
    return pd.DataFrame(rows)


def compute_lagged_spearman(
    weekly_df: pd.DataFrame,
    lags: tuple[int, ...] = (0, 1, 2, 3, 4, 6, 8),
) -> pd.DataFrame:
    """Compute Spearman rank correlations between lagged weather shocks and market outcomes."""
    specs = [
        ("Rainfall Anomaly (mm)", "rainfall_anomaly_mm", "Modal Price (Rs/qtl)", "modal_price_mean"),
        ("Rainfall Anomaly (mm)", "rainfall_anomaly_mm", "4-Week Price Volatility (%)", "volatility_4w_cv"),
        ("Rainfall Anomaly (mm)", "rainfall_anomaly_mm", "Weekly Arrivals (Tonnes/Qtl)", "quantity_sum"),
        ("Max Temp Anomaly (C)", "temp_max_anomaly_c", "Modal Price (Rs/qtl)", "modal_price_mean"),
        ("Max Temp Anomaly (C)", "temp_max_anomaly_c", "4-Week Price Volatility (%)", "volatility_4w_cv"),
        ("Max Temp Anomaly (C)", "temp_max_anomaly_c", "Weekly Arrivals (Tonnes/Qtl)", "quantity_sum"),
    ]

    rows: list[dict[str, Any]] = []
    for comm in ("Tomato", "Onion"):
        sub = (
            weekly_df[weekly_df["commodity"] == comm]
            .sort_values("week_end", kind="mergesort")
            .reset_index(drop=True)
        )
        for w_label, w_col, y_label, y_col in specs:
            for lag in lags:
                x = sub[w_col].shift(lag)
                y = sub[y_col]
                valid = x.notna() & y.notna()
                n_obs = int(valid.sum())
                if n_obs < 15:
                    rho, pval = float("nan"), float("nan")
                else:
                    res = spearmanr(x[valid], y[valid])
                    rho = float(res.statistic)
                    pval = float(res.pvalue)
                rows.append(
                    {
                        "commodity": comm,
                        "weather_driver": w_label,
                        "weather_col": w_col,
                        "outcome_metric": y_label,
                        "outcome_col": y_col,
                        "lag_weeks": int(lag),
                        "n_obs": n_obs,
                        "spearman_rho": round(rho, 4) if math.isfinite(rho) else np.nan,
                        "p_value": round(pval, 4) if math.isfinite(pval) else np.nan,
                        "significant_5pct": bool(math.isfinite(pval) and pval < 0.05),
                    }
                )
    return pd.DataFrame(rows)


def compute_shock_vs_normal(weekly_df: pd.DataFrame) -> pd.DataFrame:
    """Compare future market outcomes (2-4 weeks ahead) after weather shocks vs normal weeks."""
    rows: list[dict[str, Any]] = []
    shock_defs = [
        ("Any Weather Shock (Rain or Heat z > 1)", lambda d: d["weather_shock_flag"] == 1),
        ("Heavy Rain Week (Rain z > 1)", lambda d: d["rainfall_zscore"] > 1.0),
        ("Heat Stress Week (Temp Max z > 1)", lambda d: d["temp_max_zscore"] > 1.0),
    ]

    for comm in ("Tomato", "Onion"):
        sub = (
            weekly_df[weekly_df["commodity"] == comm]
            .sort_values("week_end", kind="mergesort")
            .reset_index(drop=True)
        )
        sub["price_lead_2w"] = sub["modal_price_mean"].shift(-2)
        sub["price_lead_4w"] = sub["modal_price_mean"].shift(-4)
        sub["vol_lead_2w"] = sub["volatility_4w_cv"].shift(-2)
        sub["qty_lead_2w"] = sub["quantity_sum"].shift(-2)
        # Forward 4-week peak price after week t (weeks t+1..t+4).
        fwd_prices = pd.concat([sub["modal_price_mean"].shift(-k) for k in range(1, 5)], axis=1)
        sub["price_peak_next_4w"] = fwd_prices.max(axis=1)

        normal_mask = sub["weather_shock_flag"] == 0
        for shock_label, mask_fn in shock_defs:
            shock_mask = mask_fn(sub).fillna(False)
            for metric_label, col in (
                ("Price +2 Weeks (Rs/qtl)", "price_lead_2w"),
                ("Price +4 Weeks (Rs/qtl)", "price_lead_4w"),
                ("Peak Price Next 4 Weeks (Rs/qtl)", "price_peak_next_4w"),
                ("4-Week Volatility +2 Weeks (%)", "vol_lead_2w"),
                ("Weekly Arrivals +2 Weeks", "qty_lead_2w"),
            ):
                s_vals = sub.loc[shock_mask, col].dropna()
                n_vals = sub.loc[normal_mask, col].dropna()
                s_mean = float(s_vals.mean()) if len(s_vals) else float("nan")
                n_mean = float(n_vals.mean()) if len(n_vals) else float("nan")
                pct_diff = ((s_mean - n_mean) / n_mean) * 100.0 if n_mean and math.isfinite(s_mean) else float("nan")
                if len(s_vals) >= 5 and len(n_vals) >= 5:
                    _, u_pval = mannwhitneyu(s_vals, n_vals, alternative="two-sided")
                    u_pval_f = float(u_pval)
                else:
                    u_pval_f = float("nan")

                rows.append(
                    {
                        "commodity": comm,
                        "shock_definition": shock_label,
                        "outcome_metric": metric_label,
                        "shock_weeks": int(len(s_vals)),
                        "normal_weeks": int(len(n_vals)),
                        "shock_mean": round(s_mean, 2) if math.isfinite(s_mean) else np.nan,
                        "normal_mean": round(n_mean, 2) if math.isfinite(n_mean) else np.nan,
                        "shock_median": round(float(s_vals.median()), 2) if len(s_vals) else np.nan,
                        "normal_median": round(float(n_vals.median()), 2) if len(n_vals) else np.nan,
                        "pct_diff_vs_normal": round(pct_diff, 2) if math.isfinite(pct_diff) else np.nan,
                        "mannwhitney_p": round(u_pval_f, 4) if math.isfinite(u_pval_f) else np.nan,
                        "significant_5pct": bool(math.isfinite(u_pval_f) and u_pval_f < 0.05),
                    }
                )
    return pd.DataFrame(rows)


def build_weekly_forecast_features(
    comm_df: pd.DataFrame,
    train_end_date: str = TRAIN_END_DATE,
) -> pd.DataFrame:
    """Create strictly causal (>= 1 week lagged) features for Model A and Model B."""
    df = comm_df.sort_values("week_end", kind="mergesort").reset_index(drop=True).copy()

    # Observed price lags (shifted by >= 1 week so target week t never leaks)
    df["price_lag1"] = df["modal_price_mean"].shift(1)
    df["price_lag2"] = df["modal_price_mean"].shift(2)
    df["price_lag3"] = df["modal_price_mean"].shift(3)
    df["price_lag4"] = df["modal_price_mean"].shift(4)
    df["price_lag8"] = df["modal_price_mean"].shift(8)

    df["price_roll4_mean"] = df["modal_price_mean"].shift(1).rolling(4, min_periods=2).mean()
    df["price_roll4_std"] = df["modal_price_mean"].shift(1).rolling(4, min_periods=2).std(ddof=1)
    df["price_roll8_mean"] = df["modal_price_mean"].shift(1).rolling(8, min_periods=3).mean()
    df["price_mom_1w"] = df["price_lag1"] - df["price_lag2"]
    df["price_pct_1w"] = np.where(
        df["price_lag2"] > 0, (df["price_mom_1w"] / df["price_lag2"]) * 100.0, np.nan
    )

    df["qty_lag1"] = df["quantity_sum"].shift(1)
    df["qty_lag2"] = df["quantity_sum"].shift(2)
    df["qty_roll4_mean"] = df["quantity_sum"].shift(1).rolling(4, min_periods=2).mean()
    df["spread_pct_lag1"] = df["price_spread_pct"].shift(1)

    # Train-only seasonal week-of-year price baseline (zero 2025 leakage)
    train_rows = df[(df["week_end"] <= train_end_date) & df["modal_price_mean"].notna()]
    woy_means = train_rows.groupby("week_of_year")["modal_price_mean"].mean().to_dict()
    global_train_mean = float(train_rows["modal_price_mean"].mean())
    df["seasonal_woy_price_mean"] = df["week_of_year"].map(woy_means).fillna(global_train_mean)

    df["woy_sin"] = np.sin(2.0 * np.pi * df["week_of_year"] / 52.0)
    df["woy_cos"] = np.cos(2.0 * np.pi * df["week_of_year"] / 52.0)

    # Multi-week lagged weather features (weeks t-1 through t-4)
    for k in (1, 2, 3, 4):
        df[f"rain_anom_lag{k}"] = df["rainfall_anomaly_mm"].shift(k)
        df[f"tmax_anom_lag{k}"] = df["temp_max_anomaly_c"].shift(k)
    for k in (1, 2, 4):
        df[f"rain_z_lag{k}"] = df["rainfall_zscore"].shift(k)
    for k in (1, 2):
        df[f"tmax_z_lag{k}"] = df["temp_max_zscore"].shift(k)
        df[f"rainy_days_lag{k}"] = df["rainy_days"].shift(k)
        df[f"shock_flag_lag{k}"] = df["weather_shock_flag"].shift(k)

    df["rain_4w_sum_lag1"] = df["rainfall_sum_mm"].shift(1).rolling(4, min_periods=1).sum()
    df["shock_count_4w_lag1"] = df["weather_shock_flag"].shift(1).rolling(4, min_periods=1).sum()
    return df


def _classify_feature_group(feat: str) -> str:
    if feat in WEATHER_FEATURES:
        return "Weather (Lags 1-4w)"
    if feat in {"seasonal_woy_price_mean", "woy_sin", "woy_cos"}:
        return "Seasonality"
    if feat.startswith("qty_"):
        return "Market Arrivals"
    return "Price & Volatility"


def evaluate_forecast_models(
    weekly_df: pd.DataFrame,
    train_end_date: str = TRAIN_END_DATE,
    test_start_date: str = TEST_START_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Train Naive, Ridge, Random Forest, and XGBoost on 2016-2024 and test on 2025."""
    metric_rows: list[dict[str, Any]] = []
    pred_rows: list[dict[str, Any]] = []
    imp_rows: list[dict[str, Any]] = []

    feature_sets = {
        "Model A (No Weather)": NO_WEATHER_FEATURES,
        "Model B (+ Weather)": NO_WEATHER_FEATURES + WEATHER_FEATURES,
    }

    for comm in ("Tomato", "Onion"):
        sub = build_weekly_forecast_features(
            weekly_df[weekly_df["commodity"] == comm],
            train_end_date=train_end_date,
        )
        train_valid = sub[
            (sub["week_end"] <= train_end_date)
            & sub["modal_price_mean"].notna()
            & sub["price_lag1"].notna()
        ].copy()
        test_valid = sub[
            (sub["week_end"] >= test_start_date)
            & sub["modal_price_mean"].notna()
            & sub["price_lag1"].notna()
        ].copy()

        y_train = train_valid["modal_price_mean"].to_numpy(dtype=float)
        y_test = test_valid["modal_price_mean"].to_numpy(dtype=float)
        naive_pred = test_valid["price_lag1"].to_numpy(dtype=float)
        naive_metrics = _compute_regression_metrics(y_test, naive_pred)

        # Store Naive baseline once per feature set cleanly or as Baseline row
        metric_rows.append(
            {
                "commodity": comm,
                "feature_set": "Baseline",
                "model_name": "Naive (Last Week)",
                "train_n": int(len(train_valid)),
                "test_n": int(len(test_valid)),
                **naive_metrics,
                "vs_naive_rmse_pct": 0.0,
            }
        )
        for dt_str, actual_v, pred_v in zip(test_valid["week_end"], y_test, naive_pred):
            pred_rows.append(
                {
                    "commodity": comm,
                    "week_end": dt_str,
                    "feature_set": "Baseline",
                    "model_name": "Naive (Last Week)",
                    "actual_price": round(float(actual_v), 2),
                    "predicted_price": round(float(pred_v), 2),
                }
            )

        for fs_name, feat_cols in feature_sets.items():
            x_train = train_valid[feat_cols].copy()
            x_test = test_valid[feat_cols].copy()

            models = {
                "Ridge": Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                        ("reg", RidgeCV(alphas=np.logspace(-2, 4, 25))),
                    ]
                ),
                "Random Forest": Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "reg",
                            RandomForestRegressor(
                                n_estimators=300,
                                max_depth=6,
                                min_samples_leaf=5,
                                random_state=42,
                                n_jobs=1,
                            ),
                        ),
                    ]
                ),
                "XGBoost": Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "reg",
                            XGBRegressor(
                                n_estimators=220,
                                max_depth=3,
                                learning_rate=0.05,
                                subsample=0.85,
                                colsample_bytree=0.85,
                                reg_lambda=2.0,
                                random_state=42,
                                n_jobs=1,
                                verbosity=0,
                            ),
                        ),
                    ]
                ),
            }

            for m_name, pipe in models.items():
                pipe.fit(x_train, y_train)
                y_pred = pipe.predict(x_test)
                m = _compute_regression_metrics(y_test, y_pred)
                vs_naive = (
                    ((m["rmse"] - naive_metrics["rmse"]) / naive_metrics["rmse"]) * 100.0
                    if naive_metrics["rmse"] > 0
                    else float("nan")
                )
                metric_rows.append(
                    {
                        "commodity": comm,
                        "feature_set": fs_name,
                        "model_name": m_name,
                        "train_n": int(len(train_valid)),
                        "test_n": int(len(test_valid)),
                        **m,
                        "vs_naive_rmse_pct": round(vs_naive, 2),
                    }
                )
                for dt_str, actual_v, pred_v in zip(test_valid["week_end"], y_test, y_pred):
                    pred_rows.append(
                        {
                            "commodity": comm,
                            "week_end": dt_str,
                            "feature_set": fs_name,
                            "model_name": m_name,
                            "actual_price": round(float(actual_v), 2),
                            "predicted_price": round(float(pred_v), 2),
                        }
                    )

                if fs_name == "Model B (+ Weather)" and m_name in ("Random Forest", "XGBoost"):
                    reg = pipe.named_steps["reg"]
                    raw_imp = np.asarray(reg.feature_importances_, dtype=float)
                    total_imp = float(raw_imp.sum()) or 1.0
                    for feat, imp_val in zip(feat_cols, raw_imp):
                        imp_rows.append(
                            {
                                "commodity": comm,
                                "model_name": m_name,
                                "feature": feat,
                                "feature_group": _classify_feature_group(feat),
                                "importance_pct": round((float(imp_val) / total_imp) * 100.0, 2),
                            }
                        )

    metrics_df = pd.DataFrame(metric_rows)
    preds_df = pd.DataFrame(pred_rows)
    imp_df = (
        pd.DataFrame(imp_rows)
        .sort_values(["commodity", "model_name", "importance_pct"], ascending=[True, True, False])
        .reset_index(drop=True)
    )
    return metrics_df, preds_df, imp_df


def generate_plots(
    weekly_df: pd.DataFrame,
    monthly_df: pd.DataFrame,
    spearman_df: pd.DataFrame,
    preds_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    plots_dir: Path,
) -> list[Path]:
    """Generate the 4 calm academic Matplotlib figures under outputs/plots/."""
    _configure_matplotlib()
    plots_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Price Trends & Rolling 4-Week Volatility (2016-2025)
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.8), sharex=True)
    for comm in ("Tomato", "Onion"):
        sub = weekly_df[weekly_df["commodity"] == comm].copy()
        dt = pd.to_datetime(sub["week_end"])
        axes[0].plot(dt, sub["modal_price_mean"], color=PALETTE[comm], linewidth=1.35, label=comm)
        axes[1].plot(dt, sub["volatility_4w_cv"], color=PALETTE[comm], linewidth=1.25, label=comm)

    split_dt = pd.to_datetime(TEST_START_DATE)
    for ax in axes:
        ax.axvline(split_dt, color="#475569", linestyle=":", linewidth=1.2)
    axes[0].set_title("Karnataka Weekly Wholesale Prices & 4-Week Volatility (2016-2025)")
    axes[0].set_ylabel("Modal Price (Rs/qtl)")
    axes[0].legend(loc="upper left", frameon=False, ncol=2)
    axes[1].set_ylabel("4-Week Rolling CV (%)")
    axes[1].set_xlabel("Week Ending Date (Dashed line = 2025 Test Split)")
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    p1 = plots_dir / "01_price_trends_volatility.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    saved.append(p1)

    # 2. Lagged Spearman Weather-Price Correlations (0-8 Weeks)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), sharey=True)
    drivers = [
        ("rainfall_anomaly_mm", "Rainfall Anomaly -> Modal Price"),
        ("temp_max_anomaly_c", "Max Temperature Anomaly -> Modal Price"),
    ]
    for ax, (w_col, title) in zip(axes, drivers):
        sub_sp = spearman_df[
            (spearman_df["weather_col"] == w_col)
            & (spearman_df["outcome_col"] == "modal_price_mean")
        ]
        lags = sorted(sub_sp["lag_weeks"].unique())
        x = np.arange(len(lags))
        width = 0.36
        for offset, comm in ((-width / 2, "Tomato"), (width / 2, "Onion")):
            c_sub = sub_sp[sub_sp["commodity"] == comm].set_index("lag_weeks").reindex(lags)
            ax.bar(
                x + offset,
                c_sub["spearman_rho"],
                width=width,
                color=PALETTE[comm],
                alpha=0.88,
                label=comm,
            )
        ax.axhline(0, color="#64748b", linewidth=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"{k}w" for k in lags])
        ax.set_xlabel("Weather Lead Time (Weeks Before Price)")
        ax.set_title(title)
        ax.legend(loc="upper right", frameon=False)
    axes[0].set_ylabel("Spearman Rank Correlation (rho)")
    fig.suptitle("Weather Shock Lead-Lag Effects on Wholesale Prices (2016-2025)", y=1.01)
    fig.tight_layout()
    p2 = plots_dir / "02_weather_shocks_and_arrivals.png"
    fig.savefig(p2, dpi=160, bbox_inches="tight")
    plt.close(fig)
    saved.append(p2)

    # 3. Item-Level CPI vs Wholesale Prices (2016-2025)
    fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.4), sharex=True)
    for ax, comm, cpi_col in (
        (axes[0], "Tomato", "tomato_cpi_index"),
        (axes[1], "Onion", "onion_cpi_index"),
    ):
        sub = monthly_df[monthly_df["commodity"] == comm].copy()
        dt = pd.to_datetime(sub["year_month"] + "-01")
        ax2 = ax.twinx()
        l1 = ax.plot(dt, sub["modal_price_mean"], color=PALETTE[comm], linewidth=1.4, label=f"{comm} Wholesale (Rs/qtl)")
        l2 = ax2.plot(dt, sub[cpi_col], color=PALETTE["Rain"], linewidth=1.35, linestyle="--", label=f"{comm} Retail CPI (2012=100)")
        ax.set_ylabel("Wholesale (Rs/qtl)", color=PALETTE[comm])
        ax2.set_ylabel("Item CPI Index", color=PALETTE["Rain"])
        ax.set_title(f"{comm}: Wholesale Mandi Price vs. MoSPI Retail CPI (2016-2025)")
        lines = l1 + l2
        labels = [ln.get_label() for ln in lines]
        ax.legend(lines, labels, loc="upper left", frameon=False, ncol=2)
    axes[1].xaxis.set_major_locator(mdates.YearLocator())
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    fig.tight_layout()
    p3 = plots_dir / "03_cpi_wholesale_comparison.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    saved.append(p3)

    # 4. 2025 Weekly Out-of-Sample Forecast Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.7))
    for ax, comm in zip(axes, ("Tomato", "Onion")):
        best_row = (
            metrics_df[(metrics_df["commodity"] == comm) & (metrics_df["feature_set"] != "Baseline")]
            .sort_values("rmse")
            .iloc[0]
        )
        b_fs = best_row["feature_set"]
        b_mod = best_row["model_name"]

        c_preds = preds_df[preds_df["commodity"] == comm]
        naive_sub = c_preds[c_preds["model_name"] == "Naive (Last Week)"].sort_values("week_end")
        best_sub = c_preds[(c_preds["feature_set"] == b_fs) & (c_preds["model_name"] == b_mod)].sort_values("week_end")
        dt = pd.to_datetime(naive_sub["week_end"])

        ax.plot(dt, naive_sub["actual_price"], color="#111827", linewidth=1.7, label="Actual 2025 Price")
        ax.plot(dt, naive_sub["predicted_price"], color="#94a3b8", linewidth=1.2, linestyle=":", label="Naive (Last Week)")
        ax.plot(dt, best_sub["predicted_price"], color=PALETTE[comm], linewidth=1.5, linestyle="--", label=f"Best: {b_mod} ({b_fs})")
        ax.set_title(f"{comm}: 2025 Out-of-Sample Weekly Forecast")
        ax.set_ylabel("Modal Price (Rs/qtl)")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    fig.tight_layout()
    p4 = plots_dir / "04_forecast_actual_vs_predicted.png"
    fig.savefig(p4, dpi=160)
    plt.close(fig)
    saved.append(p4)

    return saved


def run_analysis(workspace_root: Path) -> dict[str, Any]:
    """Run weekly EDA, Spearman/shock analysis, ML evaluation, and plot generation."""
    processed_dir = workspace_root / "data" / "processed"
    outputs_dir = workspace_root / "outputs"
    plots_dir = outputs_dir / "plots"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    # Remove obsolete OLS/HAC regression CSV if still present on disk
    stale_reg = outputs_dir / "regression_results.csv"
    if stale_reg.exists():
        stale_reg.unlink()

    weekly_df = pd.read_csv(processed_dir / "master_weekly_ka_2016_2025.csv")
    monthly_df = pd.read_csv(processed_dir / "master_monthly_ka_2016_2025.csv")

    eda_df = build_eda_comparison(weekly_df)
    spearman_df = compute_lagged_spearman(weekly_df)
    shock_df = compute_shock_vs_normal(weekly_df)
    metrics_df, preds_df, imp_df = evaluate_forecast_models(weekly_df)

    eda_df.to_csv(outputs_dir / "eda_commodity_comparison.csv", index=False)
    spearman_df.to_csv(outputs_dir / "weather_lag_correlations.csv", index=False)
    shock_df.to_csv(outputs_dir / "shock_vs_normal_comparison.csv", index=False)
    metrics_df.to_csv(outputs_dir / "forecast_metrics.csv", index=False)
    preds_df.to_csv(outputs_dir / "forecast_predictions.csv", index=False)
    imp_df.to_csv(outputs_dir / "feature_importance.csv", index=False)

    plot_paths = generate_plots(
        weekly_df=weekly_df,
        monthly_df=monthly_df,
        spearman_df=spearman_df,
        preds_df=preds_df,
        metrics_df=metrics_df,
        plots_dir=plots_dir,
    )

    summary: dict[str, Any] = {
        "scope": "Karnataka Tomato & Onion Weekly Panel (2016-2025)",
        "train_window": f"2016-01-03..{TRAIN_END_DATE}",
        "test_window": f"{TEST_START_DATE}..{weekly_df['week_end'].max()}",
        "total_weeks_per_commodity": int(len(weekly_df) // 2),
        "best_models_2025": {},
        "plots_generated": [str(p.relative_to(workspace_root)) for p in plot_paths],
    }
    for comm in ("Tomato", "Onion"):
        sub_m = metrics_df[metrics_df["commodity"] == comm]
        naive_row = sub_m[sub_m["model_name"] == "Naive (Last Week)"].iloc[0]
        ml_sub = sub_m[sub_m["feature_set"] != "Baseline"].sort_values("rmse")
        best_ml = ml_sub.iloc[0]
        mod_a = ml_sub[ml_sub["feature_set"] == "Model A (No Weather)"].sort_values("rmse").iloc[0]
        mod_b = ml_sub[ml_sub["feature_set"] == "Model B (+ Weather)"].sort_values("rmse").iloc[0]
        summary["best_models_2025"][comm] = {
            "naive_rmse": _safe_float(naive_row["rmse"]),
            "naive_mape_pct": _safe_float(naive_row["mape_pct"]),
            "best_model_name": str(best_ml["model_name"]),
            "best_feature_set": str(best_ml["feature_set"]),
            "best_rmse": _safe_float(best_ml["rmse"]),
            "best_mape_pct": _safe_float(best_ml["mape_pct"]),
            "best_r2": _safe_float(best_ml["r2"]),
            "beats_naive": bool(float(best_ml["rmse"]) < float(naive_row["rmse"])),
            "model_a_best_rmse": _safe_float(mod_a["rmse"]),
            "model_b_best_rmse": _safe_float(mod_b["rmse"]),
            "weather_helped": bool(float(mod_b["rmse"]) < float(mod_a["rmse"])),
        }

    (outputs_dir / "analysis_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> int:
    workspace_root = Path(__file__).resolve().parent.parent
    summary = run_analysis(workspace_root)
    print("Analysis complete:")
    print(json.dumps(summary, indent=2))
    print("\nForecast Metrics (2025 Test):")
    print(pd.read_csv(workspace_root / "outputs" / "forecast_metrics.csv").to_string(index=False))
    print("\nShock vs Normal Comparison (+2/+4 Weeks):")
    shock = pd.read_csv(workspace_root / "outputs" / "shock_vs_normal_comparison.csv")
    print(shock[shock["shock_definition"].str.startswith("Any Weather Shock")].to_string(index=False))
    print("\nTop Significant Spearman Lags:")
    sp = pd.read_csv(workspace_root / "outputs" / "weather_lag_correlations.csv")
    print(sp[sp["significant_5pct"]].head(12).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
