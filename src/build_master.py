"""Build clean weekly (W-SUN) and monthly master datasets for Karnataka (2016-2025).

Combines:
1. CEDA Agmarknet daily Tomato & Onion wholesale prices and arrival quantities
   (2016-01-01 to 2025-10-30, aggregated to Mon-Sun weeks without fabricating
   missing dates or June-July 2024 missing arrivals).
2. Open-Meteo Karnataka daily state-averaged weather (2016-01-01 to 2025-12-31)
   aggregated to W-SUN weeks, with week-of-year anomalies and z-scores calibrated
   STRICTLY on the 2016-2024 training window (zero 2025 test leakage).
3. MoSPI Base 2012=100 monthly item-level CPI for Tomato & Onion (2016-01..2025-12).

Outputs:
- ``data/processed/master_weekly_ka_2016_2025.csv``
- ``data/processed/master_monthly_ka_2016_2025.csv``
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

START_DATE = "2016-01-01"
TRAIN_END_YEAR = 2024
TRAIN_END_DATE = "2024-12-31"
TEST_START_DATE = "2025-01-01"


def assign_week_end(dates: pd.Series) -> pd.Series:
    """Map YYYY-MM-DD date strings to their W-SUN (Sunday) week-ending date string."""
    dt = pd.to_datetime(dates, errors="coerce")
    offset = (6 - dt.dt.weekday) % 7
    week_end = dt + pd.to_timedelta(offset, unit="D")
    return week_end.dt.strftime("%Y-%m-%d")


def compute_weekly_weather_features(
    weather_df: pd.DataFrame,
    train_end_year: int = TRAIN_END_YEAR,
) -> pd.DataFrame:
    """Aggregate daily weather to W-SUN weeks and compute train-only seasonal anomalies.

    Climatological week-of-year (1..52) mean and std for rainfall and temperature are
    fit STRICTLY on rows with ``year <= train_end_year`` so no 2025 test observations
    leak into 2016-2024 features or normal baselines.
    """
    df = weather_df.copy()
    df["date"] = df["date"].astype(str).str.slice(0, 10)
    df = df.sort_values("date", kind="mergesort").drop_duplicates(subset=["date"]).reset_index(drop=True)
    for col in ("rainfall_mm", "temp_max_c", "temp_min_c"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["week_end"] = assign_week_end(df["date"])
    df["is_rainy_day"] = (df["rainfall_mm"] >= 2.5).astype(float)

    weekly = (
        df.groupby("week_end", as_index=False)
        .agg(
            weather_days=("date", "count"),
            rainfall_sum_mm=("rainfall_mm", lambda s: s.sum(min_count=1)),
            rainfall_mean_mm=("rainfall_mm", "mean"),
            rainy_days=("is_rainy_day", lambda s: s.sum(min_count=1)),
            temp_max_mean_c=("temp_max_c", "mean"),
            temp_min_mean_c=("temp_min_c", "mean"),
        )
        .sort_values("week_end", kind="mergesort")
        .reset_index(drop=True)
    )
    weekly["temp_range_c"] = weekly["temp_max_mean_c"] - weekly["temp_min_mean_c"]

    dt_end = pd.to_datetime(weekly["week_end"])
    weekly["year"] = dt_end.dt.year.astype(int)
    weekly["week_of_year"] = dt_end.dt.isocalendar().week.astype(int).clip(upper=52)

    train_sub = weekly[weekly["year"] <= train_end_year]
    normals = (
        train_sub.groupby("week_of_year", as_index=False)
        .agg(
            rain_norm_mean=("rainfall_sum_mm", "mean"),
            rain_norm_std=("rainfall_sum_mm", lambda s: s.std(ddof=1)),
            tmax_norm_mean=("temp_max_mean_c", "mean"),
            tmax_norm_std=("temp_max_mean_c", lambda s: s.std(ddof=1)),
            tmin_norm_mean=("temp_min_mean_c", "mean"),
            tmin_norm_std=("temp_min_mean_c", lambda s: s.std(ddof=1)),
        )
    )

    weekly = weekly.merge(normals, on="week_of_year", how="left")
    weekly["rainfall_anomaly_mm"] = weekly["rainfall_sum_mm"] - weekly["rain_norm_mean"]
    weekly["rainfall_zscore"] = np.where(
        weekly["rain_norm_std"] > 1e-6,
        weekly["rainfall_anomaly_mm"] / weekly["rain_norm_std"],
        np.nan,
    )
    weekly["temp_max_anomaly_c"] = weekly["temp_max_mean_c"] - weekly["tmax_norm_mean"]
    weekly["temp_max_zscore"] = np.where(
        weekly["tmax_norm_std"] > 1e-6,
        weekly["temp_max_anomaly_c"] / weekly["tmax_norm_std"],
        np.nan,
    )
    weekly["temp_min_anomaly_c"] = weekly["temp_min_mean_c"] - weekly["tmin_norm_mean"]

    heavy_rain = weekly["rainfall_zscore"] > 1.0
    heat_stress = weekly["temp_max_zscore"] > 1.0
    weekly["weather_shock_flag"] = (heavy_rain | heat_stress).astype(int)
    weekly["shock_type"] = np.select(
        [heavy_rain & heat_stress, heavy_rain, heat_stress],
        ["Rain + Heat", "Heavy Rain", "Heat Stress"],
        default="Normal",
    )
    return weekly


def compute_weekly_commodity_features(
    weekly_calendar_df: pd.DataFrame,
    price_df: pd.DataFrame,
    qty_df: pd.DataFrame,
    commodity_name: str,
) -> pd.DataFrame:
    """Aggregate daily wholesale prices and arrival quantities to W-SUN weeks."""
    p = price_df[["date", "min_price", "max_price", "modal_price"]].copy()
    p["date"] = p["date"].astype(str).str.slice(0, 10)
    p = p.drop_duplicates(subset=["date"], keep="first")
    for col in ("min_price", "max_price", "modal_price"):
        p[col] = pd.to_numeric(p[col], errors="coerce")
    p["price_spread"] = p["max_price"] - p["min_price"]
    p["week_end"] = assign_week_end(p["date"])

    p_weekly = (
        p.groupby("week_end", as_index=False)
        .agg(
            price_days=("modal_price", "count"),
            modal_price_mean=("modal_price", "mean"),
            modal_price_median=("modal_price", "median"),
            min_price_min=("min_price", "min"),
            max_price_max=("max_price", "max"),
            modal_price_std=("modal_price", lambda s: s.std(ddof=1)),
            price_spread_mean=("price_spread", "mean"),
        )
    )

    q = qty_df[["date", "quantity"]].copy()
    q["date"] = q["date"].astype(str).str.slice(0, 10)
    q = q.drop_duplicates(subset=["date"], keep="first")
    q["quantity"] = pd.to_numeric(q["quantity"], errors="coerce")
    q["week_end"] = assign_week_end(q["date"])

    q_weekly = (
        q.groupby("week_end", as_index=False)
        .agg(
            quantity_days=("quantity", "count"),
            quantity_sum=("quantity", lambda s: s.sum(min_count=1)),
            quantity_mean=("quantity", "mean"),
        )
    )

    df = weekly_calendar_df[["week_end", "year_month", "year"]].copy()
    df["commodity"] = commodity_name
    df = df.merge(p_weekly, on="week_end", how="left").merge(q_weekly, on="week_end", how="left")
    df = df.sort_values("week_end", kind="mergesort").reset_index(drop=True)

    df["price_days"] = df["price_days"].fillna(0).astype(int)
    df["quantity_days"] = df["quantity_days"].fillna(0).astype(int)

    df["price_spread_pct"] = np.where(
        df["modal_price_mean"] > 0,
        (df["price_spread_mean"] / df["modal_price_mean"]) * 100.0,
        np.nan,
    )
    df["modal_price_cv"] = np.where(
        df["modal_price_mean"] > 0,
        (df["modal_price_std"] / df["modal_price_mean"]) * 100.0,
        np.nan,
    )

    # Strictly causal week-over-week % return over observed price weeks.
    obs = df.loc[df["modal_price_mean"].notna(), ["week_end", "modal_price_mean"]].copy()
    obs["price_wow_pct"] = obs["modal_price_mean"].pct_change(fill_method=None) * 100.0
    df = df.merge(obs[["week_end", "price_wow_pct"]], on="week_end", how="left")

    roll4_mean = df["modal_price_mean"].rolling(4, min_periods=2).mean()
    df["volatility_4w_std"] = df["modal_price_mean"].rolling(4, min_periods=2).std(ddof=1)
    df["volatility_4w_cv"] = np.where(
        roll4_mean > 0, (df["volatility_4w_std"] / roll4_mean) * 100.0, np.nan
    )

    roll8_mean = df["modal_price_mean"].rolling(8, min_periods=4).mean()
    df["volatility_8w_std"] = df["modal_price_mean"].rolling(8, min_periods=4).std(ddof=1)
    df["volatility_8w_cv"] = np.where(
        roll8_mean > 0, (df["volatility_8w_std"] / roll8_mean) * 100.0, np.nan
    )

    df["log_modal_price"] = np.where(
        df["modal_price_mean"] > 0, np.log(df["modal_price_mean"]), np.nan
    )
    df["log1p_quantity"] = np.where(
        df["quantity_sum"] >= 0, np.log1p(df["quantity_sum"]), np.nan
    )
    return df


def prepare_item_cpi_table(cpi_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize MoSPI Base 2012=100 Tomato & Onion CPI table keyed by year_month."""
    df = cpi_df.copy()
    df["year_month"] = df["year_month"].astype(str).str.strip().str.slice(0, 7)
    df = df.drop_duplicates(subset=["year_month"], keep="first")
    num_cols = [
        "tomato_cpi_index",
        "tomato_cpi_yoy_pct",
        "tomato_cpi_mom_pct",
        "onion_cpi_index",
        "onion_cpi_yoy_pct",
        "onion_cpi_mom_pct",
    ]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    keep = ["year_month"] + [c for c in num_cols if c in df.columns]
    return df[keep].sort_values("year_month", kind="mergesort").reset_index(drop=True)


def _attach_commodity_cpi(df: pd.DataFrame) -> pd.DataFrame:
    """Expose unified commodity_cpi_* columns matching each row's commodity."""
    out = df.copy()
    is_tomato = out["commodity"] == "Tomato"
    for suffix in ("index", "yoy_pct", "mom_pct"):
        t_col = f"tomato_cpi_{suffix}"
        o_col = f"onion_cpi_{suffix}"
        if t_col in out.columns and o_col in out.columns:
            out[f"commodity_cpi_{suffix}"] = np.where(
                is_tomato, out[t_col], out[o_col]
            )
    return out


def build_monthly_master(
    tomato_prices: pd.DataFrame,
    tomato_qty: pd.DataFrame,
    onion_prices: pd.DataFrame,
    onion_qty: pd.DataFrame,
    weather_raw: pd.DataFrame,
    cpi_clean: pd.DataFrame,
    max_obs_date: str,
) -> pd.DataFrame:
    """Build observed monthly wholesale + weather + item-level CPI panel (2016-01..max_obs_month)."""
    max_ym = max_obs_date[:7]
    w = weather_raw.copy()
    w["date"] = w["date"].astype(str).str.slice(0, 10)
    w["year_month"] = w["date"].str.slice(0, 7)
    for col in ("rainfall_mm", "temp_max_c", "temp_min_c"):
        w[col] = pd.to_numeric(w[col], errors="coerce")
    w = w[w["year_month"] <= max_ym]
    w_monthly = w.groupby("year_month", as_index=False).agg(
        rainfall_mm_sum=("rainfall_mm", lambda s: s.sum(min_count=1)),
        rainfall_mm_mean=("rainfall_mm", "mean"),
        temp_max_c_mean=("temp_max_c", "mean"),
        temp_min_c_mean=("temp_min_c", "mean"),
    )

    frames: list[pd.DataFrame] = []
    for cname, p_df, q_df in (
        ("Tomato", tomato_prices, tomato_qty),
        ("Onion", onion_prices, onion_qty),
    ):
        p = p_df[["date", "min_price", "max_price", "modal_price"]].copy()
        p["date"] = p["date"].astype(str).str.slice(0, 10)
        p["year_month"] = p["date"].str.slice(0, 7)
        for col in ("min_price", "max_price", "modal_price"):
            p[col] = pd.to_numeric(p[col], errors="coerce")
        p["price_spread"] = p["max_price"] - p["min_price"]

        pm = p.groupby("year_month", as_index=False).agg(
            price_days=("modal_price", "count"),
            modal_price_mean=("modal_price", "mean"),
            modal_price_median=("modal_price", "median"),
            modal_price_min=("modal_price", "min"),
            modal_price_max=("modal_price", "max"),
            modal_price_std=("modal_price", lambda s: s.std(ddof=1)),
            price_spread_mean=("price_spread", "mean"),
        )

        q = q_df[["date", "quantity"]].copy()
        q["date"] = q["date"].astype(str).str.slice(0, 10)
        q["year_month"] = q["date"].str.slice(0, 7)
        q["quantity"] = pd.to_numeric(q["quantity"], errors="coerce")
        qm = q.groupby("year_month", as_index=False).agg(
            quantity_days=("quantity", "count"),
            quantity_sum=("quantity", lambda s: s.sum(min_count=1)),
            quantity_mean=("quantity", "mean"),
        )

        all_yms = pd.DataFrame(
            {"year_month": pd.period_range("2016-01", max_ym, freq="M").strftime("%Y-%m")}
        )
        all_yms["commodity"] = cname
        comb = all_yms.merge(pm, on="year_month", how="left").merge(qm, on="year_month", how="left")
        comb["price_days"] = comb["price_days"].fillna(0).astype(int)
        comb["quantity_days"] = comb["quantity_days"].fillna(0).astype(int)
        frames.append(comb)

    monthly = pd.concat(frames, ignore_index=True)
    monthly["modal_price_cv"] = np.where(
        monthly["modal_price_mean"] > 0,
        (monthly["modal_price_std"] / monthly["modal_price_mean"]) * 100.0,
        np.nan,
    )
    monthly = monthly.merge(w_monthly, on="year_month", how="left")
    monthly = monthly.merge(cpi_clean, on="year_month", how="left")
    monthly = _attach_commodity_cpi(monthly)
    monthly = monthly.sort_values(["commodity", "year_month"], kind="mergesort").reset_index(drop=True)
    return monthly


def build_master_datasets(workspace_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load 2016-2025 raw datasets, build weekly & monthly master panels, and save CSVs."""
    raw_dir = workspace_root / "data" / "raw" / "multiyear"
    processed_dir = workspace_root / "data" / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    tomato_prices = pd.read_csv(raw_dir / "tomato_prices_ka_2016_2025.csv")
    tomato_qty = pd.read_csv(raw_dir / "tomato_quantities_ka_2016_2025.csv")
    onion_prices = pd.read_csv(raw_dir / "onion_prices_ka_2016_2025.csv")
    onion_qty = pd.read_csv(raw_dir / "onion_quantities_ka_2016_2025.csv")
    weather_raw = pd.read_csv(raw_dir / "karnataka_state_daily_weather_2016_2025.csv")
    cpi_raw = pd.read_csv(raw_dir / "cpi_tomato_onion_item_2016_2025.csv")

    max_obs_date = max(
        str(tomato_prices["date"].max())[:10],
        str(onion_prices["date"].max())[:10],
    )
    max_week_end = assign_week_end(pd.Series([max_obs_date])).iloc[0]

    weather_weekly = compute_weekly_weather_features(weather_raw, train_end_year=TRAIN_END_YEAR)
    weather_weekly = weather_weekly[weather_weekly["week_end"] <= max_week_end].copy()

    weekly_cal = pd.DataFrame(
        {
            "week_end": weather_weekly["week_end"].tolist(),
            "year_month": weather_weekly["week_end"].str.slice(0, 7).tolist(),
            "year": weather_weekly["year"].tolist(),
        }
    )

    cpi_clean = prepare_item_cpi_table(cpi_raw)

    tomato_weekly = compute_weekly_commodity_features(weekly_cal, tomato_prices, tomato_qty, "Tomato")
    onion_weekly = compute_weekly_commodity_features(weekly_cal, onion_prices, onion_qty, "Onion")

    weather_merge_cols = [
        c
        for c in weather_weekly.columns
        if c not in {"year"}
    ]
    weekly_master = pd.concat([tomato_weekly, onion_weekly], ignore_index=True)
    weekly_master = weekly_master.merge(weather_weekly[weather_merge_cols], on="week_end", how="left")
    weekly_master = weekly_master.merge(cpi_clean, on="year_month", how="left")
    weekly_master = _attach_commodity_cpi(weekly_master)
    weekly_master["split"] = np.where(
        weekly_master["week_end"] <= TRAIN_END_DATE, "train", "test"
    )
    weekly_master = weekly_master.sort_values(["commodity", "week_end"], kind="mergesort").reset_index(drop=True)

    monthly_master = build_monthly_master(
        tomato_prices=tomato_prices,
        tomato_qty=tomato_qty,
        onion_prices=onion_prices,
        onion_qty=onion_qty,
        weather_raw=weather_raw,
        cpi_clean=cpi_clean,
        max_obs_date=max_obs_date,
    )

    weekly_path = processed_dir / "master_weekly_ka_2016_2025.csv"
    monthly_path = processed_dir / "master_monthly_ka_2016_2025.csv"
    weekly_master.to_csv(weekly_path, index=False)
    monthly_master.to_csv(monthly_path, index=False)
    return weekly_master, monthly_master


def main() -> int:
    workspace_root = Path(__file__).resolve().parent.parent
    weekly_df, monthly_df = build_master_datasets(workspace_root)
    print(
        f"Saved data/processed/master_weekly_ka_2016_2025.csv -> "
        f"rows={len(weekly_df)}, cols={len(weekly_df.columns)}, "
        f"range={weekly_df['week_end'].min()}..{weekly_df['week_end'].max()}"
    )
    for comm, grp in weekly_df.groupby("commodity"):
        train_n = int((grp["split"] == "train").sum())
        test_n = int((grp["split"] == "test").sum())
        obs_p = int(grp["modal_price_mean"].notna().sum())
        obs_q = int(grp["quantity_sum"].notna().sum())
        shocks = int(grp["weather_shock_flag"].sum())
        print(
            f"  [{comm}] weeks={len(grp)} (train={train_n}, test={test_n}), "
            f"price_weeks={obs_p}, qty_weeks={obs_q}, shock_weeks={shocks}"
        )

    print(
        f"Saved data/processed/master_monthly_ka_2016_2025.csv -> "
        f"rows={len(monthly_df)}, range={monthly_df['year_month'].min()}..{monthly_df['year_month'].max()}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
