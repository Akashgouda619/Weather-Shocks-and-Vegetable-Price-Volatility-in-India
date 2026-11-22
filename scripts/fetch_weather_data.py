"""Download FY 2024-25 daily historical weather data for Karnataka from Open-Meteo.

Fetches ``precipitation_sum``, ``temperature_2m_max``, and ``temperature_2m_min``
(with ``timezone=Asia/Kolkata``) from 2024-04-01 to 2025-03-31 across 8
representative Karnataka agricultural/mandi hubs and writes:
1. ``data/raw/weather/karnataka_district_weather_2024_25.csv``
2. ``data/raw/weather/karnataka_state_daily_weather_2024_25.csv``
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd
import requests

OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"
START_DATE = "2024-04-01"
END_DATE = "2025-03-31"
TIMEZONE = "Asia/Kolkata"
DAILY_VARS = "precipitation_sum,temperature_2m_max,temperature_2m_min"

KARNATAKA_HUBS: list[tuple[str, float, float]] = [
    ("Bengaluru", 12.9716, 77.5946),
    ("Kolar", 13.1367, 78.1292),
    ("Mysuru", 12.2958, 76.6394),
    ("Davangere", 14.4644, 75.9218),
    ("Shivamogga", 13.9299, 75.5681),
    ("Hubballi-Dharwad", 15.3647, 75.1240),
    ("Belagavi", 15.8497, 74.4977),
    ("Kalaburagi", 17.3297, 76.8343),
]

DISTRICT_FILENAME = "karnataka_district_weather_2024_25.csv"
STATE_FILENAME = "karnataka_state_daily_weather_2024_25.csv"


def fetch_hub_weather(
    session: requests.Session,
    location: str,
    latitude: float,
    longitude: float,
) -> list[dict[str, Any]]:
    """Query Open-Meteo Historical Weather API for one Karnataka hub."""
    params = {
        "latitude": latitude,
        "longitude": longitude,
        "start_date": START_DATE,
        "end_date": END_DATE,
        "daily": DAILY_VARS,
        "timezone": TIMEZONE,
    }

    payload: dict[str, Any] | None = None
    for attempt in range(1, 4):
        try:
            resp = session.get(OPEN_METEO_URL, params=params, timeout=(15, 45))
            if resp.status_code in (429, 500, 502, 503, 504):
                if attempt < 3:
                    wait_s = 2 * attempt
                    print(
                        f"[Open-Meteo][retry {attempt}/3] {location} "
                        f"HTTP {resp.status_code}, sleeping {wait_s}s"
                    )
                    time.sleep(wait_s)
                    continue
            resp.raise_for_status()
            payload = resp.json()
            break
        except requests.RequestException as exc:
            if attempt < 3:
                wait_s = 2 * attempt
                print(
                    f"[Open-Meteo][retry {attempt}/3] {location} "
                    f"error ({type(exc).__name__}), sleeping {wait_s}s"
                )
                time.sleep(wait_s)
                continue
            raise RuntimeError(
                f"Open-Meteo request failed for {location}: {exc}"
            ) from exc

    if not isinstance(payload, dict) or "daily" not in payload:
        raise RuntimeError(f"Unexpected Open-Meteo payload for {location}.")

    daily = payload["daily"]
    dates = daily.get("time", [])
    precip = daily.get("precipitation_sum", [])
    tmax = daily.get("temperature_2m_max", [])
    tmin = daily.get("temperature_2m_min", [])

    if not (len(dates) == len(precip) == len(tmax) == len(tmin)):
        raise RuntimeError(
            f"Mismatched daily series lengths from Open-Meteo for {location}."
        )
    if not dates:
        raise RuntimeError(f"Open-Meteo returned 0 daily rows for {location}.")

    rows: list[dict[str, Any]] = []
    for d_str, p_val, mx_val, mn_val in zip(dates, precip, tmax, tmin):
        rows.append(
            {
                "date": str(d_str)[:10],
                "location": location,
                "latitude": latitude,
                "longitude": longitude,
                "precipitation_sum": p_val,
                "temperature_2m_max": mx_val,
                "temperature_2m_min": mn_val,
            }
        )

    print(f"[Open-Meteo][200] {location} ({latitude}, {longitude}) -> days={len(rows)}")
    return rows


def build_district_weather_df(raw_rows: list[dict[str, Any]]) -> tuple[pd.DataFrame, int]:
    """Validate, coerce numerics, and deduplicate hub rows without imputation."""
    cols = [
        "date",
        "location",
        "latitude",
        "longitude",
        "precipitation_sum",
        "temperature_2m_max",
        "temperature_2m_min",
    ]
    df = pd.DataFrame(raw_rows, columns=cols)
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].copy()

    for col in ("latitude", "longitude", "precipitation_sum", "temperature_2m_max", "temperature_2m_min"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    pre_dedup = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["date", "location"], keep="first")
    dups_removed = pre_dedup - len(df)

    df = df.sort_values(["location", "date"], kind="mergesort").reset_index(drop=True)
    return df[cols], dups_removed


def build_state_daily_weather(district_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate hub weather by date (mean across hubs) without inventing dates."""
    state_df = (
        district_df.groupby("date", as_index=False)
        .agg(
            rainfall_mm=("precipitation_sum", "mean"),
            temp_max_c=("temperature_2m_max", "mean"),
            temp_min_c=("temperature_2m_min", "mean"),
        )
        .sort_values("date", kind="mergesort")
        .reset_index(drop=True)
    )
    return state_df[["date", "rainfall_mm", "temp_max_c", "temp_min_c"]]


def print_dataset_report(
    csv_path: Path,
    workspace_root: Path,
    metric_cols: list[str],
    dups_removed: int = 0,
) -> None:
    """Read back a saved CSV and print row count, date range, nulls, and summary stats."""
    df = pd.read_csv(csv_path)
    rel_path = csv_path.relative_to(workspace_root).as_posix()

    non_null_dates = df["date"].dropna().astype(str)
    date_range = (
        f"{non_null_dates.min()} .. {non_null_dates.max()} ({non_null_dates.nunique()} unique days)"
        if not non_null_dates.empty
        else "N/A"
    )
    total_missing = int(df.isna().sum().sum())
    missing_by_col = {col: int(cnt) for col, cnt in df.isna().sum().items()}

    print(f"\n--- {rel_path} ---")
    print(f"Rows: {len(df)} | Duplicates removed: {dups_removed}")
    print(f"Date range: {date_range}")
    print(f"Missing values (total={total_missing}): {missing_by_col}")
    print("Summary statistics:")
    print(df[metric_cols].describe().round(4).to_string())


def main() -> int:
    workspace_root = Path(__file__).resolve().parent.parent
    weather_dir = workspace_root / "data" / "raw" / "weather"
    weather_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()
    all_rows: list[dict[str, Any]] = []
    for idx, (location, lat, lon) in enumerate(KARNATAKA_HUBS):
        if idx > 0:
            time.sleep(0.15)
        all_rows.extend(fetch_hub_weather(session, location, lat, lon))

    district_df, dups_removed = build_district_weather_df(all_rows)
    state_df = build_state_daily_weather(district_df)

    district_path = weather_dir / DISTRICT_FILENAME
    state_path = weather_dir / STATE_FILENAME

    district_df.to_csv(district_path, index=False)
    state_df.to_csv(state_path, index=False)

    print_dataset_report(
        district_path,
        workspace_root,
        metric_cols=["precipitation_sum", "temperature_2m_max", "temperature_2m_min"],
        dups_removed=dups_removed,
    )
    print_dataset_report(
        state_path,
        workspace_root,
        metric_cols=["rainfall_mm", "temp_max_c", "temp_min_c"],
        dups_removed=0,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

