"""Download FY 2024-25 CEDA Agmarknet and Open-Meteo datasets for Karnataka.

Downloads:
1. CEDA Agmarknet daily Tomato & Onion prices and quantities for Karnataka
   across FY 2024-25 (2024-04-01 to 2025-03-31) into ``data/raw/ceda/``.
2. Open-Meteo daily historical weather (precipitation_sum, temperature_2m_max,
   temperature_2m_min in Asia/Kolkata) for 8 major Karnataka market/district
   locations into ``data/raw/weather/karnataka_daily_weather_2024_25.csv``.
"""

from __future__ import annotations

import argparse
import calendar
from dataclasses import dataclass
from datetime import date, datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

import pandas as pd
import requests

CEDA_BASE_URL = "https://api.ceda.ashoka.edu.in/v1"
OPEN_METEO_URL = "https://archive-api.open-meteo.com/v1/archive"

START_DATE = "2024-04-01"
END_DATE = "2025-03-31"
TARGET_STATE = "Karnataka"
TARGET_COMMODITIES = ["Tomato", "Onion"]

KARNATAKA_WEATHER_LOCATIONS: list[dict[str, Any]] = [
    {
        "location": "Bengaluru",
        "latitude": 12.9716,
        "longitude": 77.5946,
        "census_district_id": 572,
        "census_district_name": "Bangalore",
    },
    {
        "location": "Kolar",
        "latitude": 13.1362,
        "longitude": 78.1291,
        "census_district_id": 581,
        "census_district_name": "Kolar",
    },
    {
        "location": "Mysuru",
        "latitude": 12.2958,
        "longitude": 76.6394,
        "census_district_id": 577,
        "census_district_name": "Mysore",
    },
    {
        "location": "Hubballi-Dharwad",
        "latitude": 15.3647,
        "longitude": 75.1240,
        "census_district_id": 562,
        "census_district_name": "Dharwad",
    },
    {
        "location": "Davangere",
        "latitude": 14.4644,
        "longitude": 75.9218,
        "census_district_id": 567,
        "census_district_name": "Davanagere",
    },
    {
        "location": "Shivamogga",
        "latitude": 13.9299,
        "longitude": 75.5681,
        "census_district_id": 568,
        "census_district_name": "Shimoga",
    },
    {
        "location": "Belagavi",
        "latitude": 15.8497,
        "longitude": 74.4977,
        "census_district_id": 555,
        "census_district_name": "Belgaum",
    },
    {
        "location": "Kalaburagi",
        "latitude": 17.3297,
        "longitude": 76.8343,
        "census_district_id": 579,
        "census_district_name": "Gulbarga",
    },
]

CEDA_OUTPUT_FILES: dict[tuple[str, str], str] = {
    ("Tomato", "prices"): "tomato_prices_ka_2024_25.csv",
    ("Tomato", "quantities"): "tomato_quantities_ka_2024_25.csv",
    ("Onion", "prices"): "onion_prices_ka_2024_25.csv",
    ("Onion", "quantities"): "onion_quantities_ka_2024_25.csv",
}
WEATHER_OUTPUT_FILENAME = "karnataka_daily_weather_2024_25.csv"
MARKETS_CATALOG_FILENAME = "karnataka_markets_catalog.csv"


class CedaGatewayTimeoutError(RuntimeError):
    """Raised when the CEDA API returns HTTP 504 or read timeout after retries."""


@dataclass
class DatasetReport:
    """Summary metadata captured while writing a CSV output."""

    path: Path
    duplicates_removed: int


def _clean_secret_value(raw_value: str) -> str:
    """Normalize quotes and optional Bearer prefix without logging secret text."""
    value = raw_value.strip()
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        value = value[1:-1].strip()
    if value.lower().startswith("bearer "):
        value = value[7:].strip()
    return value


def load_ceda_api_key(env_path: Path) -> str:
    """Load CEDA_API_KEY from environment or .env without exposing its value.

    Supports both ``KEY=VALUE`` and ``KEY: VALUE`` lines and works whether or
    not ``python-dotenv`` is installed.
    """
    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]

        if env_path.exists():
            load_dotenv(env_path, override=False)
    except ImportError:
        pass

    env_val = os.environ.get("CEDA_API_KEY", "")
    cleaned = _clean_secret_value(env_val)
    if cleaned:
        return cleaned

    if env_path.exists():
        text = env_path.read_text(encoding="utf-8-sig")
        for raw_line in text.splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if line.lower().startswith("export "):
                line = line[7:].strip()

            eq_idx = line.find("=")
            colon_idx = line.find(":")
            candidates = [idx for idx in (eq_idx, colon_idx) if idx != -1]
            if not candidates:
                continue
            sep_idx = min(candidates)
            key_name = line[:sep_idx].strip()
            if key_name == "CEDA_API_KEY":
                parsed = _clean_secret_value(line[sep_idx + 1 :])
                if parsed:
                    os.environ["CEDA_API_KEY"] = parsed
                    return parsed

    raise RuntimeError(
        f"CEDA_API_KEY was not found or is empty in environment or {env_path}."
    )


def generate_month_chunks(
    start_str: str, end_str: str, chunk_months: int = 2
) -> list[tuple[str, str]]:
    """Split an inclusive YYYY-MM-DD range into 1-month or 2-month calendar chunks."""
    if chunk_months not in (1, 2):
        raise ValueError(f"chunk_months must be 1 or 2, got {chunk_months}")

    start_dt = datetime.strptime(start_str, "%Y-%m-%d").date()
    end_dt = datetime.strptime(end_str, "%Y-%m-%d").date()
    if start_dt > end_dt:
        raise ValueError(f"start_date {start_str} > end_date {end_str}")

    chunks: list[tuple[str, str]] = []
    cursor = start_dt
    while cursor <= end_dt:
        year = cursor.year
        month = cursor.month
        target_month_idx = (month - 1) + (chunk_months - 1)
        end_year = year + target_month_idx // 12
        end_month = (target_month_idx % 12) + 1
        last_dom = calendar.monthrange(end_year, end_month)[1]
        chunk_end = min(date(end_year, end_month, last_dom), end_dt)

        chunks.append((cursor.isoformat(), chunk_end.isoformat()))
        cursor = chunk_end + timedelta(days=1)

    return chunks


def extract_ceda_data(payload: Any) -> list[dict[str, Any]]:
    """Extract row records from CEDA's nested response envelope."""
    if isinstance(payload, list):
        return [row for row in payload if isinstance(row, dict)]
    if not isinstance(payload, dict):
        return []

    output = payload.get("output")
    if isinstance(output, dict):
        for key in ("data", "commodities", "geographies", "markets"):
            val = output.get(key)
            if isinstance(val, list):
                return [row for row in val if isinstance(row, dict)]
    elif isinstance(output, list):
        return [row for row in output if isinstance(row, dict)]

    for key in ("data", "commodities", "geographies", "markets"):
        val = payload.get(key)
        if isinstance(val, list):
            return [row for row in val if isinstance(row, dict)]

    return []


class CedaClient:
    """Thin resilient client for the CEDA Data Portal Agmarknet v1 API."""

    def __init__(
        self,
        api_key: str,
        cache_dir: Path,
        refresh_cache: bool = False,
        wait_on_rate_limit: bool = False,
        request_delay: float = 0.25,
    ) -> None:
        self._session = requests.Session()
        self._session.headers.update(
            {
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            }
        )
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.refresh_cache = refresh_cache
        self.wait_on_rate_limit = wait_on_rate_limit
        self.request_delay = request_delay
        self.api_calls_made = 0

    def _cache_path(
        self, method: str, path: str, body: dict[str, Any] | None
    ) -> Path:
        raw_sig = json.dumps(
            {"method": method.upper(), "path": path, "body": body or {}},
            sort_keys=True,
        )
        digest = hashlib.sha256(raw_sig.encode("utf-8")).hexdigest()[:16]
        slug = path.strip("/").replace("/", "_")
        return self.cache_dir / f"{slug}_{digest}.json"

    def _parse_reset_seconds(self, response: requests.Response) -> int:
        for header_name in ("Retry-After", "RateLimit-Reset"):
            raw = response.headers.get(header_name)
            if raw and raw.strip().isdigit():
                return max(int(raw.strip()), 1)
        return 3600

    def _request_json(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        label: str = "",
    ) -> Any:
        cache_file = self._cache_path(method, path, body)
        if not self.refresh_cache and cache_file.exists():
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            rows = extract_ceda_data(cached)
            print(f"[CEDA][cache] {label or path} -> rows={len(rows)}")
            return cached

        url = f"{CEDA_BASE_URL}{path}"
        max_transient_attempts = 3
        transient_attempt = 0

        while True:
            if self.api_calls_made > 0 and self.request_delay > 0:
                time.sleep(self.request_delay)

            t0 = time.monotonic()
            try:
                response = self._session.request(
                    method=method.upper(),
                    url=url,
                    json=body if method.upper() != "GET" else None,
                    timeout=(15, 75),
                )
                self.api_calls_made += 1
            except (requests.ReadTimeout, requests.ConnectTimeout) as exc:
                transient_attempt += 1
                if transient_attempt < max_transient_attempts:
                    wait_s = 3 * transient_attempt
                    print(
                        f"[CEDA][retry] {label or path} timeout "
                        f"({transient_attempt}/{max_transient_attempts}), sleeping {wait_s}s"
                    )
                    time.sleep(wait_s)
                    continue
                raise CedaGatewayTimeoutError(
                    f"CEDA request {path} timed out after {max_transient_attempts} attempts"
                ) from exc
            except requests.RequestException as exc:
                transient_attempt += 1
                if transient_attempt < max_transient_attempts:
                    wait_s = 3 * transient_attempt
                    print(
                        f"[CEDA][retry] {label or path} network error "
                        f"({transient_attempt}/{max_transient_attempts}), sleeping {wait_s}s"
                    )
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(f"CEDA request {path} failed: {type(exc).__name__}") from exc

            elapsed = time.monotonic() - t0
            rem = response.headers.get("RateLimit-Remaining", "?")
            reset_s = response.headers.get("RateLimit-Reset", "?")

            if response.status_code == 401:
                raise RuntimeError(
                    "CEDA API returned 401 Unauthorized. Check CEDA_API_KEY in .env."
                )

            if response.status_code == 429:
                wait_seconds = self._parse_reset_seconds(response) + 2
                if self.wait_on_rate_limit:
                    print(
                        f"[CEDA][429] Rate limit reached on {label or path}; "
                        f"sleeping {wait_seconds}s for window reset..."
                    )
                    time.sleep(wait_seconds)
                    continue
                raise RuntimeError(
                    f"CEDA API rate limit (429) exceeded on {label or path}. "
                    f"Reset in ~{wait_seconds}s. Previously fetched chunks are cached "
                    f"under {self.cache_dir}; re-run with --wait-on-rate-limit or after reset."
                )

            if response.status_code in (502, 503, 504):
                transient_attempt += 1
                if transient_attempt < max_transient_attempts:
                    wait_s = 3 * transient_attempt
                    print(
                        f"[CEDA][{response.status_code}] {label or path} "
                        f"({transient_attempt}/{max_transient_attempts}), sleeping {wait_s}s"
                    )
                    time.sleep(wait_s)
                    continue
                if response.status_code == 504:
                    raise CedaGatewayTimeoutError(
                        f"CEDA endpoint {path} returned 504 Gateway Time-out."
                    )
                raise RuntimeError(
                    f"CEDA endpoint {path} failed with HTTP {response.status_code}."
                )

            if response.status_code != 200:
                snippet = response.text[:250].replace("\n", " ")
                raise RuntimeError(
                    f"CEDA endpoint {path} returned HTTP {response.status_code}: {snippet}"
                )

            payload = response.json()
            rows = extract_ceda_data(payload)
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
            print(
                f"[CEDA][{response.status_code}] {label or path} "
                f"dt={elapsed:.2f}s rows={len(rows)} rem={rem} reset={reset_s}s"
            )
            return payload

    def get_commodities(self) -> list[dict[str, Any]]:
        """GET /agmarknet/commodities."""
        payload = self._request_json(
            "GET", "/agmarknet/commodities", label="GET /agmarknet/commodities"
        )
        return extract_ceda_data(payload)

    def get_geographies(self) -> list[dict[str, Any]]:
        """GET /agmarknet/geographies."""
        payload = self._request_json(
            "GET", "/agmarknet/geographies", label="GET /agmarknet/geographies"
        )
        return extract_ceda_data(payload)

    def get_markets(
        self,
        commodity_id: int,
        state_id: int,
        district_id: int,
        indicator: str,
    ) -> list[dict[str, Any]]:
        """POST /agmarknet/markets."""
        body = {
            "commodity_id": commodity_id,
            "state_id": state_id,
            "district_id": district_id,
            "indicator": indicator,
        }
        payload = self._request_json(
            "POST",
            "/agmarknet/markets",
            body=body,
            label=f"markets comm={commodity_id} dist={district_id} ind={indicator}",
        )
        return extract_ceda_data(payload)

    def get_prices(
        self,
        commodity_id: int,
        state_id: int,
        from_date: str,
        to_date: str,
        district_ids: list[int] | None = None,
        market_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """POST /agmarknet/prices."""
        body: dict[str, Any] = {
            "commodity_id": commodity_id,
            "state_id": state_id,
            "from_date": from_date,
            "to_date": to_date,
        }
        if district_ids:
            body["district_id"] = district_ids
        if market_ids:
            body["market_id"] = market_ids
        scope = f"dist={district_ids}" if district_ids else "state"
        payload = self._request_json(
            "POST",
            "/agmarknet/prices",
            body=body,
            label=f"prices comm={commodity_id} {scope} {from_date}..{to_date}",
        )
        return extract_ceda_data(payload)

    def get_quantities(
        self,
        commodity_id: int,
        state_id: int,
        from_date: str,
        to_date: str,
        district_ids: list[int] | None = None,
        market_ids: list[int] | None = None,
    ) -> list[dict[str, Any]]:
        """POST /agmarknet/quantities."""
        body: dict[str, Any] = {
            "commodity_id": commodity_id,
            "state_id": state_id,
            "from_date": from_date,
            "to_date": to_date,
        }
        if district_ids:
            body["district_id"] = district_ids
        if market_ids:
            body["market_id"] = market_ids
        scope = f"dist={district_ids}" if district_ids else "state"
        payload = self._request_json(
            "POST",
            "/agmarknet/quantities",
            body=body,
            label=f"quantities comm={commodity_id} {scope} {from_date}..{to_date}",
        )
        return extract_ceda_data(payload)


def resolve_commodity_ids(
    commodities: list[dict[str, Any]], names: list[str]
) -> dict[str, int]:
    """Match exact commodity names case-insensitively."""
    lookup: dict[str, int] = {}
    for item in commodities:
        cname = str(item.get("commodity_name") or item.get("name") or "").strip()
        cid = item.get("commodity_id", item.get("id"))
        if cname and cid is not None:
            lookup[cname.lower()] = int(cid)

    resolved: dict[str, int] = {}
    for name in names:
        cid = lookup.get(name.strip().lower())
        if cid is None:
            raise RuntimeError(
                f"Commodity '{name}' not found in /agmarknet/commodities response."
            )
        resolved[name] = cid
    return resolved


def resolve_karnataka_geography(
    geographies: list[dict[str, Any]], state_name: str
) -> tuple[int, dict[int, str]]:
    """Resolve state_id and district_id -> district_name mapping for Karnataka."""
    target_lower = state_name.strip().lower()
    state_id: int | None = None
    districts: dict[int, str] = {}

    for entry in geographies:
        sname = str(
            entry.get("census_state_name") or entry.get("state_name") or ""
        ).strip()
        if sname.lower() != target_lower:
            continue
        sid = entry.get("census_state_id", entry.get("state_id"))
        if sid is not None:
            state_id = int(sid)

        if isinstance(entry.get("districts"), list):
            for dist in entry["districts"]:
                did = dist.get("census_district_id", dist.get("district_id"))
                dname = str(
                    dist.get("census_district_name") or dist.get("district_name") or ""
                ).strip()
                if did is not None and dname:
                    districts[int(did)] = dname
        else:
            did = entry.get("census_district_id", entry.get("district_id"))
            dname = str(
                entry.get("census_district_name") or entry.get("district_name") or ""
            ).strip()
            if did is not None and dname:
                districts[int(did)] = dname

    if state_id is None:
        raise RuntimeError(f"State '{state_name}' not found in /agmarknet/geographies.")
    if not districts:
        raise RuntimeError(f"No districts found for '{state_name}' in geographies.")

    return state_id, districts


def _fetch_district_with_split(
    fetcher: Any,
    commodity_id: int,
    state_id: int,
    district_id: int,
    from_date: str,
    to_date: str,
) -> list[dict[str, Any]]:
    """Fetch district-level records and bisect date range automatically on HTTP 504."""
    try:
        return fetcher(
            commodity_id=commodity_id,
            state_id=state_id,
            from_date=from_date,
            to_date=to_date,
            district_ids=[district_id],
        )
    except CedaGatewayTimeoutError:
        start_dt = datetime.strptime(from_date, "%Y-%m-%d").date()
        end_dt = datetime.strptime(to_date, "%Y-%m-%d").date()
        if start_dt >= end_dt:
            raise
        mid_dt = start_dt + timedelta(days=(end_dt - start_dt).days // 2)
        left = _fetch_district_with_split(
            fetcher, commodity_id, state_id, district_id, from_date, mid_dt.isoformat()
        )
        right = _fetch_district_with_split(
            fetcher,
            commodity_id,
            state_id,
            district_id,
            (mid_dt + timedelta(days=1)).isoformat(),
            to_date,
        )
        return left + right


def _collect_markets_catalog(
    client: CedaClient,
    commodity_ids: dict[str, int],
    state_id: int,
    district_ids: list[int],
    district_names: dict[int, str],
    out_dir: Path,
) -> dict[tuple[int, str, int, int], str]:
    """Query /agmarknet/markets for target districts and persist a catalog CSV."""
    catalog_rows: list[dict[str, Any]] = []
    market_lookup: dict[tuple[int, str, int, int], str] = {}

    for cname, cid in commodity_ids.items():
        for ind in ("price", "quantity"):
            for did in district_ids:
                markets = client.get_markets(
                    commodity_id=cid,
                    state_id=state_id,
                    district_id=did,
                    indicator=ind,
                )
                for mkt in markets:
                    mid = mkt.get("market_id")
                    mname = str(mkt.get("market_name") or "").strip()
                    if mid is None:
                        continue
                    mid_int = int(mid)
                    market_lookup[(cid, ind, did, mid_int)] = mname
                    catalog_rows.append(
                        {
                            "commodity_id": cid,
                            "commodity_name": cname,
                            "indicator": ind,
                            "census_state_id": state_id,
                            "state_name": TARGET_STATE,
                            "census_district_id": did,
                            "district_name": district_names.get(did, ""),
                            "market_id": mid_int,
                            "market_name": mname,
                        }
                    )

    if catalog_rows:
        cat_df = pd.DataFrame(catalog_rows).drop_duplicates(
            subset=["commodity_id", "indicator", "census_district_id", "market_id"]
        )
        cat_df = cat_df.sort_values(
            ["commodity_id", "indicator", "census_district_id", "market_id"]
        )
        cat_df.to_csv(out_dir / MARKETS_CATALOG_FILENAME, index=False)

    return market_lookup


def _normalize_and_save_ceda(
    records: list[dict[str, Any]],
    commodity_id: int,
    commodity_name: str,
    state_id: int,
    indicator: str,
    district_names: dict[int, str],
    market_lookup: dict[tuple[int, str, int, int], str],
    output_path: Path,
) -> DatasetReport:
    """Clean, deduplicate without imputation, order columns, and write CEDA CSV."""
    metric_cols = (
        ["min_price", "max_price", "modal_price"]
        if indicator == "prices"
        else ["quantity"]
    )
    ind_singular = "price" if indicator == "prices" else "quantity"

    if not records:
        empty_cols = [
            "date",
            "commodity_id",
            "commodity_name",
            "census_state_id",
            "state_name",
            *metric_cols,
        ]
        pd.DataFrame(columns=empty_cols).to_csv(output_path, index=False)
        return DatasetReport(path=output_path, duplicates_removed=0)

    df = pd.DataFrame(records)
    parsed_dates = pd.to_datetime(df["date"], errors="coerce", utc=True)
    df["date"] = parsed_dates.dt.strftime("%Y-%m-%d")
    df = df[df["date"].notna()].copy()
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].copy()

    df["commodity_id"] = pd.to_numeric(df.get("commodity_id", commodity_id), errors="coerce").astype("Int64")
    df["commodity_name"] = commodity_name
    df["census_state_id"] = pd.to_numeric(df.get("census_state_id", state_id), errors="coerce").astype("Int64")
    df["state_name"] = TARGET_STATE

    if "census_district_id" in df.columns:
        df["census_district_id"] = pd.to_numeric(
            df["census_district_id"], errors="coerce"
        ).astype("Int64")
        df["district_name"] = df["census_district_id"].map(
            lambda x: district_names.get(int(x), pd.NA) if pd.notna(x) else pd.NA
        )

    if "market_id" in df.columns:
        df["market_id"] = pd.to_numeric(df["market_id"], errors="coerce").astype("Int64")
        if market_lookup:
            def _lookup_market(row: pd.Series) -> Any:
                did = row.get("census_district_id")
                mid = row.get("market_id")
                if pd.isna(did) or pd.isna(mid):
                    return pd.NA
                return market_lookup.get(
                    (commodity_id, ind_singular, int(did), int(mid)), pd.NA
                )

            df["market_name"] = df.apply(_lookup_market, axis=1)

    for col in metric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    pre_dedup_count = len(df)
    df = df.drop_duplicates()

    key_candidates = [
        "date",
        "commodity_id",
        "census_state_id",
        "census_district_id",
        "market_id",
    ]
    key_cols = [col for col in key_candidates if col in df.columns]
    df = df.drop_duplicates(subset=key_cols, keep="first")
    duplicates_removed = pre_dedup_count - len(df)

    sort_cols = [
        col
        for col in ("date", "census_district_id", "market_id")
        if col in df.columns
    ]
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    preferred_order = [
        "date",
        "commodity_id",
        "commodity_name",
        "census_state_id",
        "state_name",
        "census_district_id",
        "district_name",
        "market_id",
        "market_name",
        *metric_cols,
    ]
    ordered_cols = [col for col in preferred_order if col in df.columns]
    extra_cols = [col for col in df.columns if col not in ordered_cols]
    df = df[ordered_cols + extra_cols]

    df.to_csv(output_path, index=False)
    return DatasetReport(path=output_path, duplicates_removed=duplicates_removed)


def download_ceda_datasets(
    client: CedaClient,
    out_dir: Path,
    level: str,
    chunk_months: int,
    districts_scope: str,
    fetch_markets: bool,
) -> list[DatasetReport]:
    """Download Tomato & Onion price and quantity datasets from CEDA Agmarknet."""
    out_dir.mkdir(parents=True, exist_ok=True)

    commodities = client.get_commodities()
    commodity_ids = resolve_commodity_ids(commodities, TARGET_COMMODITIES)
    print(f"[CEDA] Resolved commodities: {commodity_ids}")

    geographies = client.get_geographies()
    state_id, district_names = resolve_karnataka_geography(geographies, TARGET_STATE)
    print(
        f"[CEDA] Resolved state '{TARGET_STATE}' -> state_id={state_id} "
        f"({len(district_names)} districts)"
    )

    major_district_ids = [
        loc["census_district_id"] for loc in KARNATAKA_WEATHER_LOCATIONS
    ]
    target_district_ids = (
        sorted(district_names.keys())
        if districts_scope == "all"
        else major_district_ids
    )

    market_lookup: dict[tuple[int, str, int, int], str] = {}
    if level == "market" or fetch_markets:
        market_lookup = _collect_markets_catalog(
            client=client,
            commodity_ids=commodity_ids,
            state_id=state_id,
            district_ids=target_district_ids,
            district_names=district_names,
            out_dir=out_dir,
        )
        print(f"[CEDA] Collected {len(market_lookup)} commodity-market entries.")

    chunks = generate_month_chunks(START_DATE, END_DATE, chunk_months=chunk_months)
    print(f"[CEDA] Level={level}, chunks={len(chunks)} ({chunk_months}-month windows)")

    reports: list[DatasetReport] = []
    for cname in TARGET_COMMODITIES:
        cid = commodity_ids[cname]
        for indicator in ("prices", "quantities"):
            fetcher = client.get_prices if indicator == "prices" else client.get_quantities
            records: list[dict[str, Any]] = []

            if level == "state":
                for c_start, c_end in chunks:
                    records.extend(
                        fetcher(
                            commodity_id=cid,
                            state_id=state_id,
                            from_date=c_start,
                            to_date=c_end,
                        )
                    )
            else:
                for did in target_district_ids:
                    for c_start, c_end in chunks:
                        records.extend(
                            _fetch_district_with_split(
                                fetcher=fetcher,
                                commodity_id=cid,
                                state_id=state_id,
                                district_id=did,
                                from_date=c_start,
                                to_date=c_end,
                            )
                        )

            out_path = out_dir / CEDA_OUTPUT_FILES[(cname, indicator)]
            report = _normalize_and_save_ceda(
                records=records,
                commodity_id=cid,
                commodity_name=cname,
                state_id=state_id,
                indicator=indicator,
                district_names=district_names,
                market_lookup=market_lookup,
                output_path=out_path,
            )
            reports.append(report)

    return reports


def download_open_meteo_weather(out_dir: Path) -> DatasetReport:
    """Fetch daily historical weather for 8 major Karnataka coordinates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / WEATHER_OUTPUT_FILENAME

    session = requests.Session()
    all_rows: list[dict[str, Any]] = []

    for loc in KARNATAKA_WEATHER_LOCATIONS:
        params = {
            "latitude": loc["latitude"],
            "longitude": loc["longitude"],
            "start_date": START_DATE,
            "end_date": END_DATE,
            "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min",
            "timezone": "Asia/Kolkata",
        }
        payload: dict[str, Any] | None = None
        for attempt in range(1, 4):
            try:
                resp = session.get(OPEN_METEO_URL, params=params, timeout=(15, 45))
                if resp.status_code in (429, 500, 502, 503, 504):
                    if attempt < 3:
                        time.sleep(2 * attempt)
                        continue
                resp.raise_for_status()
                payload = resp.json()
                break
            except requests.RequestException as exc:
                if attempt < 3:
                    time.sleep(2 * attempt)
                    continue
                raise RuntimeError(
                    f"Open-Meteo request failed for {loc['location']}: {exc}"
                ) from exc

        assert payload is not None
        daily = payload.get("daily", {})
        dates = daily.get("time", [])
        precip = daily.get("precipitation_sum", [])
        tmax = daily.get("temperature_2m_max", [])
        tmin = daily.get("temperature_2m_min", [])

        if not (len(dates) == len(precip) == len(tmax) == len(tmin)):
            raise RuntimeError(
                f"Mismatched daily series lengths from Open-Meteo for {loc['location']}."
            )

        for d_str, p_val, mx_val, mn_val in zip(dates, precip, tmax, tmin):
            all_rows.append(
                {
                    "date": str(d_str)[:10],
                    "location": loc["location"],
                    "census_district_id": loc["census_district_id"],
                    "census_district_name": loc["census_district_name"],
                    "latitude": loc["latitude"],
                    "longitude": loc["longitude"],
                    "precipitation_sum": p_val,
                    "temperature_2m_max": mx_val,
                    "temperature_2m_min": mn_val,
                }
            )
        print(f"[Open-Meteo][200] {loc['location']} -> days={len(dates)}")
        time.sleep(0.15)

    df = pd.DataFrame(all_rows)
    df = df[(df["date"] >= START_DATE) & (df["date"] <= END_DATE)].copy()

    for col in ("precipitation_sum", "temperature_2m_max", "temperature_2m_min"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    pre_dedup_count = len(df)
    df = df.drop_duplicates()
    df = df.drop_duplicates(subset=["date", "location"], keep="first")
    duplicates_removed = pre_dedup_count - len(df)

    df = df.sort_values(["location", "date"], kind="mergesort").reset_index(drop=True)
    df.to_csv(out_path, index=False)
    return DatasetReport(path=out_path, duplicates_removed=duplicates_removed)


def print_summary_table(reports: list[DatasetReport], workspace_root: Path) -> None:
    """Read back each saved CSV and print row counts, date ranges, and missingness."""
    table_rows: list[dict[str, str]] = []
    for rep in reports:
        df = pd.read_csv(rep.path)
        rel_path = rep.path.relative_to(workspace_root).as_posix()

        if "date" in df.columns and df["date"].notna().any():
            non_null_dates = df["date"].dropna().astype(str)
            date_range = (
                f"{non_null_dates.min()} .. {non_null_dates.max()} "
                f"({non_null_dates.nunique()}d)"
            )
        else:
            date_range = "N/A"

        total_missing = int(df.isna().sum().sum())
        per_col_missing = ", ".join(
            f"{col}:{int(cnt)}" for col, cnt in df.isna().sum().items()
        )
        table_rows.append(
            {
                "File": rel_path,
                "Rows": str(len(df)),
                "DupsRemoved": str(rep.duplicates_removed),
                "DateRange": date_range,
                "TotalMissing": str(total_missing),
                "MissingByColumn": per_col_missing,
            }
        )

    headers = [
        "File",
        "Rows",
        "DupsRemoved",
        "DateRange",
        "TotalMissing",
        "MissingByColumn",
    ]
    widths = {
        h: max(len(h), *(len(r[h]) for r in table_rows)) if table_rows else len(h)
        for h in headers
    }

    sep = "+-" + "-+-".join("-" * widths[h] for h in headers) + "-+"
    header_line = "| " + " | ".join(h.ljust(widths[h]) for h in headers) + " |"

    print("\n=== Dataset Download Summary ===")
    print(sep)
    print(header_line)
    print(sep)
    for row in table_rows:
        print("| " + " | ".join(row[h].ljust(widths[h]) for h in headers) + " |")
    print(sep)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Karnataka FY 2024-25 CEDA Agmarknet and Open-Meteo datasets."
    )
    parser.add_argument(
        "--level",
        choices=("state", "market"),
        default="state",
        help="CEDA aggregation level (default: state, fits 40 req/hr limit cleanly).",
    )
    parser.add_argument(
        "--chunk-months",
        type=int,
        choices=(1, 2),
        default=2,
        help="Chunk size in months for CEDA date queries (default: 2).",
    )
    parser.add_argument(
        "--districts",
        choices=("major", "all"),
        default="major",
        help="District scope when --level market or --fetch-markets is set (default: major).",
    )
    parser.add_argument(
        "--fetch-markets",
        action="store_true",
        help="Also query /agmarknet/markets and save karnataka_markets_catalog.csv.",
    )
    parser.add_argument(
        "--wait-on-rate-limit",
        action="store_true",
        help="Sleep until RateLimit-Reset if HTTP 429 occurs instead of failing fast.",
    )
    parser.add_argument(
        "--refresh-cache",
        action="store_true",
        help="Ignore cached CEDA JSON chunks and re-fetch from the API.",
    )
    parser.add_argument(
        "--skip-ceda",
        action="store_true",
        help="Skip CEDA Agmarknet download.",
    )
    parser.add_argument(
        "--skip-weather",
        action="store_true",
        help="Skip Open-Meteo weather download.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workspace_root = Path(__file__).resolve().parent.parent
    env_path = workspace_root / ".env"
    ceda_dir = workspace_root / "data" / "raw" / "ceda"
    weather_dir = workspace_root / "data" / "raw" / "weather"

    reports: list[DatasetReport] = []

    if not args.skip_ceda:
        api_key = load_ceda_api_key(env_path)
        client = CedaClient(
            api_key=api_key,
            cache_dir=ceda_dir / "_cache",
            refresh_cache=args.refresh_cache,
            wait_on_rate_limit=args.wait_on_rate_limit,
        )
        reports.extend(
            download_ceda_datasets(
                client=client,
                out_dir=ceda_dir,
                level=args.level,
                chunk_months=args.chunk_months,
                districts_scope=args.districts,
                fetch_markets=args.fetch_markets,
            )
        )
    else:
        for (cname, indicator), filename in CEDA_OUTPUT_FILES.items():
            existing = ceda_dir / filename
            if existing.exists():
                reports.append(DatasetReport(path=existing, duplicates_removed=0))

    if not args.skip_weather:
        reports.append(download_open_meteo_weather(weather_dir))
    else:
        existing_weather = weather_dir / WEATHER_OUTPUT_FILENAME
        if existing_weather.exists():
            reports.append(DatasetReport(path=existing_weather, duplicates_removed=0))

    if reports:
        print_summary_table(reports, workspace_root)
    else:
        print("No datasets were downloaded or found to summarize.")

    return 0


if __name__ == "__main__":
    sys.exit(main())

