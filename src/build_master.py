"""Build clean daily and monthly master datasets for Karnataka (FY 2024-25).

Combines:
1. CEDA Agmarknet daily Tomato & Onion wholesale prices and arrival quantities
   (keeping June-July 2024 missing arrivals strictly as NaN; never imputed).
2. Open-Meteo Karnataka daily state-averaged weather with strictly causal
   (backward-looking) trailing 30-day anomalies.
3. MoSPI Base 2012=100 monthly CPI series mapped by ``year_month`` (``YYYY-MM``)
   with explicit ``cpi_`` prefixes so consumer inflation stays distinct from
   wholesale mandi prices.

Outputs:
- ``data/processed/master_daily_ka_2024_25.csv`` (730 rows = 365 days x 2 commodities)
- ``data/processed/master_monthly_ka_2024_25.csv`` (24 rows = 12 months x 2 commodities)
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

START_DATE = "2024-04-01"
END_DATE = "2025-03-31"

CPI_RENAME_MAP: dict[str, str] = {
    "national_cpi_general": "cpi_national_general",
    "national_cpi_cfpi": "cpi_national_cfpi",
    "national_cpi_food_beverages": "cpi_national_food_beverages",
    "national_cpi_vegetables": "cpi_national_vegetables",
    "karnataka_cpi_general": "cpi_karnataka_general",
    "karnataka_cpi_food_beverages": "cpi_karnataka_food_beverages",
    "karnataka_cpi_vegetables": "cpi_karnataka_vegetables",
    "tamil_nadu_cpi_general": "cpi_tamil_nadu_general",
    "tamil_nadu_cpi_vegetables": "cpi_tamil_nadu_vegetables",
    "maharashtra_cpi_general": "cpi_maharashtra_general",
    "maharashtra_cpi_vegetables": "cpi_maharashtra_vegetables",
    "national_cpi_general_yoy_pct": "cpi_national_general_yoy_pct",
    "national_cpi_cfpi_yoy_pct": "cpi_national_cfpi_yoy_pct",
    "national_cpi_vegetables_yoy_pct": "cpi_national_vegetables_yoy_pct",
    "karnataka_cpi_general_yoy_pct": "cpi_karnataka_general_yoy_pct",
    "karnataka_cpi_vegetables_yoy_pct": "cpi_karnataka_vegetables_yoy_pct",
    "tamil_nadu_cpi_general_yoy_pct": "cpi_tamil_nadu_general_yoy_pct",
    "maharashtra_cpi_general_yoy_pct": "cpi_maharashtra_general_yoy_pct",
    "national_cpi_general_mom_pct": "cpi_national_general_mom_pct",
    "national_cpi_cfpi_mom_pct": "cpi_national_cfpi_mom_pct",
    "national_cpi_vegetables_mom_pct": "cpi_national_vegetables_mom_pct",
    "karnataka_cpi_general_mom_pct": "cpi_karnataka_general_mom_pct",
    "karnataka_cpi_vegetables_mom_pct": "cpi_karnataka_vegetables_mom_pct",
}


def compute_weather_features(weather_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly backward-looking trailing 30-day weather anomalies.

    Baseline formula for day ``t``:
        ``baseline[t] = mean(series[t-30 : t-1])`` (using ``shift(1)`` and
        ``min_periods=7`` so no day-``t`` or future observations leak into the
        baseline).
        ``anomaly[t] = series[t] - baseline[t]``
    """
    df = weather_df.copy()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df = df.sort_values("date", kind="mergesort").drop_duplicates(subset=["date"]).reset_index(drop=True)

    for col in ("rainfall_mm", "temp_max_c", "temp_min_c"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["rainfall_30d_baseline"] = df["rainfall_mm"].shift(1).rolling(30, min_periods=7).mean()
    df["rainfall_anomaly_mm"] = df["rainfall_mm"] - df["rainfall_30d_baseline"]
    df["rainfall_7d_sum"] = df["rainfall_mm"].rolling(7, min_periods=1).sum()

    df["temp_max_30d_baseline"] = df["temp_max_c"].shift(1).rolling(30, min_periods=7).mean()
    df["temp_max_anomaly_c"] = df["temp_max_c"] - df["temp_max_30d_baseline"]

    df["temp_min_30d_baseline"] = df["temp_min_c"].shift(1).rolling(30, min_periods=7).mean()
    df["temp_min_anomaly_c"] = df["temp_min_c"] - df["temp_min_30d_baseline"]

    df["temp_range_c"] = df["temp_max_c"] - df["temp_min_c"]
    return df


def compute_commodity_daily_features(
    calendar_df: pd.DataFrame,
    price_df: pd.DataFrame,
    qty_df: pd.DataFrame,
    commodity_name: str,
) -> pd.DataFrame:
    """Align wholesale prices & arrivals onto the daily calendar without imputation."""
    cal = calendar_df[["date", "year_month"]].copy()
    cal["commodity"] = commodity_name

    p = price_df[["date", "min_price", "max_price", "modal_price"]].copy()
    p["date"] = p["date"].astype(str).str.slice(0, 10)
    p = p.drop_duplicates(subset=["date"], keep="first")

    q = qty_df[["date", "quantity"]].copy()
    q["date"] = q["date"].astype(str).str.slice(0, 10)
    q = q.drop_duplicates(subset=["date"], keep="first")

    df = cal.merge(p, on="date", how="left").merge(q, on="date", how="left")
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)

    for col in ("min_price", "max_price", "modal_price", "quantity"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["price_spread"] = df["max_price"] - df["min_price"]
    df["price_spread_pct"] = np.where(
        df["modal_price"] > 0,
        (df["price_spread"] / df["modal_price"]) * 100.0,
        np.nan,
    )

    # Daily percentage return across consecutive observed trading days only.
    obs = df.loc[df["modal_price"].notna(), ["date", "modal_price"]].copy()
    obs["price_pct_change"] = obs["modal_price"].pct_change(fill_method=None) * 100.0
    df = df.merge(obs[["date", "price_pct_change"]], on="date", how="left")

    # Strictly causal rolling volatility over trailing calendar windows.
    roll14_mean = df["modal_price"].rolling(14, min_periods=5).mean()
    df["volatility_14d_std"] = df["modal_price"].rolling(14, min_periods=5).std(ddof=1)
    df["volatility_14d_cv"] = np.where(
        roll14_mean > 0, (df["volatility_14d_std"] / roll14_mean) * 100.0, np.nan
    )

    roll30_mean = df["modal_price"].rolling(30, min_periods=10).mean()
    df["volatility_30d_std"] = df["modal_price"].rolling(30, min_periods=10).std(ddof=1)
    df["volatility_30d_cv"] = np.where(
        roll30_mean > 0, (df["volatility_30d_std"] / roll30_mean) * 100.0, np.nan
    )

    df["log_modal_price"] = np.where(df["modal_price"] > 0, np.log(df["modal_price"]), np.nan)
    df["log1p_quantity"] = np.where(df["quantity"] >= 0, np.log1p(df["quantity"]), np.nan)
    return df


def prepare_cpi_table(cpi_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize monthly CPI column names with explicit ``cpi_`` prefix."""
    df = cpi_df.copy()
    df["year_month"] = df["year_month"].astype(str).str.strip().str.slice(0, 7)
    df = df.drop_duplicates(subset=["year_month"], keep="first")
    rename_cols = {k: v for k, v in CPI_RENAME_MAP.items() if k in df.columns}
    df = df.rename(columns=rename_cols)
    keep_cols = ["year_month"] + [v for v in CPI_RENAME_MAP.values() if v in df.columns]
    return df[keep_cols].sort_values("year_month", kind="mergesort").reset_index(drop=True)


def build_monthly_master(daily_df: pd.DataFrame, cpi_clean_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate daily master dataset to monthly commodity panel without imputing gaps."""
    grouped = daily_df.groupby(["year_month", "commodity"], as_index=False)
    monthly = grouped.agg(
        price_days=("modal_price", "count"),
        modal_price_mean=("modal_price", "mean"),
        modal_price_median=("modal_price", "median"),
        modal_price_min=("modal_price", "min"),
        modal_price_max=("modal_price", "max"),
        modal_price_std=("modal_price", "std"),
        price_spread_mean=("price_spread", "mean"),
        volatility_14d_cv_mean=("volatility_14d_cv", "mean"),
        volatility_30d_cv_mean=("volatility_30d_cv", "mean"),
        quantity_days=("quantity", "count"),
        quantity_sum=("quantity", lambda s: s.sum(min_count=1)),
        quantity_mean=("quantity", "mean"),
        rainfall_mm_sum=("rainfall_mm", "sum"),
        rainfall_mm_mean=("rainfall_mm", "mean"),
        rainfall_anomaly_mean=("rainfall_anomaly_mm", "mean"),
        temp_max_c_mean=("temp_max_c", "mean"),
        temp_min_c_mean=("temp_min_c", "mean"),
        temp_max_anomaly_mean=("temp_max_anomaly_c", "mean"),
    )
    monthly["modal_price_cv"] = np.where(
        monthly["modal_price_mean"] > 0,
        (monthly["modal_price_std"] / monthly["modal_price_mean"]) * 100.0,
        np.nan,
    )
    monthly = monthly.merge(cpi_clean_df, on="year_month", how="left")
    monthly = monthly.sort_values(["commodity", "year_month"], kind="mergesort").reset_index(drop=True)
    return monthly


def build_master_datasets(workspace_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw datasets, construct master daily & monthly DataFrames, and save CSVs."""
    raw_ceda = workspace_root / "data" / "raw" / "ceda"
    raw_weather = workspace_root / "data" / "raw" / "weather"
    raw_cpi = workspace_root / "data" / "raw" / "cpi"
    processed_dir = workspace_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    tomato_prices = pd.read_csv(raw_ceda / "tomato_prices_ka_2024_25.csv")
    tomato_qty = pd.read_csv(raw_ceda / "tomato_quantities_ka_2024_25.csv")
    onion_prices = pd.read_csv(raw_ceda / "onion_prices_ka_2024_25.csv")
    onion_qty = pd.read_csv(raw_ceda / "onion_quantities_ka_2024_25.csv")
    weather_raw = pd.read_csv(raw_weather / "karnataka_state_daily_weather_2024_25.csv")
    cpi_raw = pd.read_csv(raw_cpi / "cpi_monthly_summary_2024_25.csv")

    calendar_dates = pd.date_range(START_DATE, END_DATE, freq="D").strftime("%Y-%m-%d")
    calendar_df = pd.DataFrame(
        {"date": calendar_dates, "year_month": [d[:7] for d in calendar_dates]}
    )

    weather_feat = compute_weather_features(weather_raw)
    cpi_clean = prepare_cpi_table(cpi_raw)

    tomato_daily = compute_commodity_daily_features(calendar_df, tomato_prices, tomato_qty, "Tomato")
    onion_daily = compute_commodity_daily_features(calendar_df, onion_prices, onion_qty, "Onion")

    daily_master = pd.concat([tomato_daily, onion_daily], ignore_index=True)
    daily_master = daily_master.merge(weather_feat, on="date", how="left")
    daily_master = daily_master.merge(cpi_clean, on="year_month", how="left")
    daily_master = daily_master.sort_values(["commodity", "date"], kind="mergesort").reset_index(drop=True)

    monthly_master = build_monthly_master(daily_master, cpi_clean)

    daily_path = processed_dir / "master_daily_ka_2024_25.csv"
    monthly_path = processed_dir / "master_monthly_ka_2024_25.csv"
    daily_master.to_csv(daily_path, index=False)
    monthly_master.to_csv(monthly_path, index=False)

    return daily_master, monthly_master


def main() -> int:
    workspace_root = Path(__file__).resolve().parent.parent
    daily_df, monthly_df = build_master_datasets(workspace_root)

    print(f"Saved data/processed/master_daily_ka_2024_25.csv -> rows={len(daily_df)}, cols={len(daily_df.columns)}")
    for comm, grp in daily_df.groupby("commodity"):
        jun_jul_qty = int(grp[grp["year_month"].isin(["2024-06", "2024-07"])]["quantity"].notna().sum())
        print(
            f"  [{comm}] price_days={int(grp['modal_price'].notna().sum())}/365, "
            f"qty_days={int(grp['quantity'].notna().sum())}/365, "
            f"jun_jul_qty_nonnull={jun_jul_qty}"
        )

    print(f"Saved data/processed/master_monthly_ka_2024_25.csv -> rows={len(monthly_df)}, cols={len(monthly_df.columns)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

