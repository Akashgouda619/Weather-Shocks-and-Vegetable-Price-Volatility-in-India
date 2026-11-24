"""Download 10-year (2016-2025) Karnataka vegetable, weather, and CPI datasets.

Fetches without fabricating or forward-filling missing records:
1. CEDA Agmarknet state-level Karnataka (state_id=29) daily Tomato (78) & Onion (23)
   prices and arrival quantities in five 2-year chunks (2016-01-01 to 2025-12-31;
   20 API calls total, staying within CEDA's 40 req/hour budget).
2. Open-Meteo daily archive weather (2016-01-01 to 2025-12-31, Asia/Kolkata) for the
   8 major Karnataka agricultural/market hubs, averaged into a daily state series.
3. MoSPI Item-Level CPI (Base 2012=100) for Tomato & Onion across 2016-01..2025-12
   (120 months) via parallel workers with per-page JSON caching.

All outputs are written cleanly to ``data/raw/multiyear/``.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.download_datasets import (  # noqa: E402
    KARNATAKA_WEATHER_LOCATIONS,
    OPEN_METEO_URL,
    CedaClient,
    load_ceda_api_key,
)
from scripts.fetch_cpi_data import (  # noqa: E402
    HTTP_HEADERS,
    MOSPI_CPI_ITEM_API_URL,
    _compute_strict_mom_pct,
    _get_json_with_retry,
)

START_DATE = "2016-01-01"
END_DATE = "2025-12-31"
TARGET_STATE_ID = 29
TARGET_STATE_NAME = "Karnataka"
COMMODITY_SPECS: dict[str, int] = {"Tomato": 78, "Onion": 23}

TWO_YEAR_CHUNKS: list[tuple[str, str]] = [
    ("2016-01-01", "2017-12-31"),
    ("2018-01-01", "2019-12-31"),
    ("2020-01-01", "2021-12-31"),
    ("2022-01-01", "2023-12-31"),
    ("2024-01-01", "2025-12-31"),
]

RAW_MULTIYEAR_DIR = ROOT / "data" / "raw" / "multiyear"
CACHE_DIR = RAW_MULTIYEAR_DIR / "_cache"

_THREAD_LOCAL = threading.local()


def _get_thread_session() -> requests.Session:
    """Return a thread-local requests.Session configured with browser-like headers."""
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        sess.headers.update(HTTP_HEADERS)
        _THREAD_LOCAL.session = sess
    return sess


def _normalize_ceda_records(
    records: list[dict[str, Any]],
    commodity_id: int,
    commodity_name: str,
    indicator: str,
    output_path: Path,
) -> pd.DataFrame:
    """Deduplicate and format CEDA state-level daily records without imputation."""
    metric_cols = (
        ["min_price", "max_price", "modal_price"]
        if indicator == "prices"
        else ["quantity"]
    )
    ordered_cols = [
        "date",
        "commodity_id",
        "commodity_name",
        "census_state_id",
        "state_name",
        *metric_cols,
    ]
    if not records:
        empty_df = pd.DataFrame(columns=ordered_cols)
        empty_df.to_csv(output_path, index=False)
        return empty_df

    df = pd.DataFrame(records)
    parsed_dates = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df["date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    df = df[df["date"].notna()].copy()
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].copy()

    df["commodity_id"] = commodity_id
    df["commodity_name"] = commodity_name
    df["census_state_id"] = TARGET_STATE_ID
    df["state_name"] = TARGET_STATE_NAME

    for col in metric_cols:
        df[col] = (
            pd.to_numeric(df[col], errors="coerce")
            if col in df.columns
            else float("nan")
        )

    df = df.drop_duplicates(subset=["date"], keep="last")
    df = df.sort_values("date", kind="mergesort").reset_index(drop=True)
    df = df[ordered_cols]
    df.to_csv(output_path, index=False)
    return df


def download_ceda_multiyear() -> dict[str, pd.DataFrame]:
    """Download 2016-2025 state-level Tomato & Onion prices and quantities from CEDA."""
    api_key = load_ceda_api_key(ROOT / ".env")
    client = CedaClient(
        api_key=api_key,
        cache_dir=CACHE_DIR,
        refresh_cache=False,
        wait_on_rate_limit=True,
        request_delay=0.25,
    )

    outputs: dict[str, pd.DataFrame] = {}
    for cname, cid in COMMODITY_SPECS.items():
        for indicator in ("prices", "quantities"):
            fetcher = client.get_prices if indicator == "prices" else client.get_quantities
            records: list[dict[str, Any]] = []
            for c_start, c_end in TWO_YEAR_CHUNKS:
                chunk_rows = fetcher(
                    commodity_id=cid,
                    state_id=TARGET_STATE_ID,
                    from_date=c_start,
                    to_date=c_end,
                )
                records.extend(chunk_rows)

            fname = f"{cname.lower()}_{indicator}_ka_2016_2025.csv"
            out_path = RAW_MULTIYEAR_DIR / fname
            df = _normalize_ceda_records(
                records=records,
                commodity_id=cid,
                commodity_name=cname,
                indicator=indicator,
                output_path=out_path,
            )
            outputs[fname] = df
            date_rng = f"{df['date'].min()}..{df['date'].max()}" if not df.empty else "empty"
            print(f"[CEDA] Saved {fname}: rows={len(df)}, range={date_rng}")

    print(f"[CEDA] Total fresh HTTP calls this run: {client.api_calls_made}")
    return outputs


def _slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def download_open_meteo_multiyear() -> pd.DataFrame:
    """Download 2016-2025 Open-Meteo daily weather for 8 Karnataka hubs and average."""
    session = requests.Session()
    all_rows: list[dict[str, Any]] = []

    for loc in KARNATAKA_WEATHER_LOCATIONS:
        slug = _slugify(loc["location"])
        cache_path = CACHE_DIR / f"open_meteo_{slug}_2016_2025.json"

        if cache_path.exists():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
            source = "cache"
        else:
            params = {
                "latitude": loc["latitude"],
                "longitude": loc["longitude"],
                "start_date": START_DATE,
                "end_date": END_DATE,
                "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min",
                "timezone": "Asia/Kolkata",
            }
            payload = _get_json_with_retry(
                session=session,
                url=OPEN_METEO_URL,
                params=params,
                label=f"Open-Meteo {loc['location']} 2016-2025",
            )
            cache_path.write_text(json.dumps(payload), encoding="utf-8")
            source = "api"
            time.sleep(0.15)

        daily = payload.get("daily") or {}
        dates = daily.get("time") or []
        precip = daily.get("precipitation_sum") or []
        tmax = daily.get("temperature_2m_max") or []
        tmin = daily.get("temperature_2m_min") or []

        for idx, d_str in enumerate(dates):
            all_rows.append(
                {
                    "date": str(d_str),
                    "location": loc["location"],
                    "rainfall_mm": precip[idx] if idx < len(precip) else None,
                    "temp_max_c": tmax[idx] if idx < len(tmax) else None,
                    "temp_min_c": tmin[idx] if idx < len(tmin) else None,
                }
            )
        print(f"[Weather][{source}] {loc['location']}: days={len(dates)}")

    hub_df = pd.DataFrame(all_rows)
    for col in ("rainfall_mm", "temp_max_c", "temp_min_c"):
        hub_df[col] = pd.to_numeric(hub_df[col], errors="coerce")

    state_df = (
        hub_df.groupby("date", as_index=False)
        .agg(
            rainfall_mm=("rainfall_mm", "mean"),
            temp_max_c=("temp_max_c", "mean"),
            temp_min_c=("temp_min_c", "mean"),
        )
        .sort_values("date", kind="mergesort")
        .reset_index(drop=True)
    )
    out_path = RAW_MULTIYEAR_DIR / "karnataka_state_daily_weather_2016_2025.csv"
    state_df.to_csv(out_path, index=False)
    print(
        f"[Weather] Saved {out_path.name}: rows={len(state_df)}, "
        f"range={state_df['date'].min()}..{state_df['date'].max()}"
    )
    return state_df


def _fetch_single_month_item_cpi(year: int, month_code: int) -> dict[str, Any]:
    """Fetch Tomato and Onion item-level CPI for one (year, month) with JSON cache."""
    session = _get_thread_session()
    page = 1
    total_pages = 1
    matches: dict[str, dict[str, Any]] = {}

    while page <= total_pages:
        cache_path = CACHE_DIR / f"mospi_item_{year:04d}_{month_code:02d}_p{page}.json"
        if cache_path.exists():
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        else:
            params = {
                "base_year": "2012",
                "year": str(year),
                "month_code": str(month_code),
                "Format": "JSON",
                "limit": "200",
                "page": str(page),
            }
            payload = _get_json_with_retry(
                session=session,
                url=MOSPI_CPI_ITEM_API_URL,
                params=params,
                label=f"MoSPI item {year:04d}-{month_code:02d} p{page}",
            )
            cache_path.write_text(json.dumps(payload), encoding="utf-8")

        meta = payload.get("meta_data") or {}
        total_pages = int(meta.get("totalPages") or 1)
        for rec in payload.get("data") or []:
            item_name = str(rec.get("item") or "").strip()
            if item_name in {"Tomato", "Onion"}:
                matches[item_name] = rec
        page += 1

    ym = f"{year:04d}-{month_code:02d}"
    tom = matches.get("Tomato", {})
    oni = matches.get("Onion", {})
    return {
        "year_month": ym,
        "tomato_cpi_index": pd.to_numeric(tom.get("index"), errors="coerce"),
        "tomato_cpi_yoy_pct": pd.to_numeric(tom.get("inflation"), errors="coerce"),
        "onion_cpi_index": pd.to_numeric(oni.get("index"), errors="coerce"),
        "onion_cpi_yoy_pct": pd.to_numeric(oni.get("inflation"), errors="coerce"),
        "baseyear": str(tom.get("baseyear") or oni.get("baseyear") or "2012").strip(),
        "status": str(tom.get("status") or oni.get("status") or "").strip(),
    }


def download_mospi_item_cpi_multiyear() -> pd.DataFrame:
    """Download 2016-01..2025-12 item-level CPI for Tomato and Onion."""
    ym_pairs = [(yr, mo) for yr in range(2016, 2026) for mo in range(1, 13)]
    rows: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = {
            executor.submit(_fetch_single_month_item_cpi, yr, mo): (yr, mo)
            for yr, mo in ym_pairs
        }
        for fut in as_completed(futures):
            rows.append(fut.result())

    df = (
        pd.DataFrame(rows)
        .sort_values("year_month", kind="mergesort")
        .reset_index(drop=True)
    )
    months = df["year_month"].tolist()
    df["tomato_cpi_mom_pct"] = _compute_strict_mom_pct(df["tomato_cpi_index"], months)
    df["onion_cpi_mom_pct"] = _compute_strict_mom_pct(df["onion_cpi_index"], months)

    cols = [
        "year_month",
        "tomato_cpi_index",
        "tomato_cpi_yoy_pct",
        "tomato_cpi_mom_pct",
        "onion_cpi_index",
        "onion_cpi_yoy_pct",
        "onion_cpi_mom_pct",
        "baseyear",
        "status",
    ]
    df = df[cols]
    out_path = RAW_MULTIYEAR_DIR / "cpi_tomato_onion_item_2016_2025.csv"
    df.to_csv(out_path, index=False)
    print(
        f"[MoSPI-Item] Saved {out_path.name}: rows={len(df)}, "
        f"range={df['year_month'].min()}..{df['year_month'].max()}, "
        f"tomato_nonnull={int(df['tomato_cpi_index'].notna().sum())}, "
        f"onion_nonnull={int(df['onion_cpi_index'].notna().sum())}"
    )
    return df


def main() -> int:
    RAW_MULTIYEAR_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. Downloading CEDA 2016-2025 Tomato & Onion Prices/Quantities ===")
    download_ceda_multiyear()

    print("\n=== 2. Downloading Open-Meteo 2016-2025 Karnataka Weather (8 hubs) ===")
    download_open_meteo_multiyear()

    print("\n=== 3. Downloading MoSPI 2016-2025 Item-Level CPI (Tomato & Onion) ===")
    download_mospi_item_cpi_multiyear()

    print("\nMulti-year raw datasets saved successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

