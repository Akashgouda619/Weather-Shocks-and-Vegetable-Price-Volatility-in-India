"""Fetch and standardize MoSPI Base 2012=100 monthly CPI data for FY 2024-25.

Workflow:
1. Checks the MoSPI CPI web page and e-Sankhyiki CPI catalogue endpoints.
2. Fetches official Base 2012=100 CPI records (April 2024 - March 2025) from
   MoSPI's public e-Sankhyiki API (``https://api.mospi.gov.in/api/cpi/getCPIIndex``)
   for All India, Karnataka, Tamil Nadu, and Maharashtra across Rural, Urban,
   and Combined sectors.
3. Also provides ``--parse-local [PATH]`` to clean and standardize a manually
   downloaded CPI CSV/XLSX file placed under ``data/raw/cpi/`` without ever
   inventing or imputing missing values.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import time
from typing import Any

import pandas as pd
import requests

ESANKHYIKI_CATALOGUE_URL = "https://esankhyiki.mospi.gov.in/catalogue-main/catalogue?product=CPI"
MOSPI_PRODUCT_URL = "https://www.mospi.gov.in/themes/product/9-consumer-price-index-cpi"
MOSPI_CPI_API_URL = "https://api.mospi.gov.in/api/cpi/getCPIIndex"
MOSPI_CPI_ITEM_API_URL = "https://api.mospi.gov.in/api/cpi/getItemIndex"

# Verified MoSPI state codes: 99=All India, 29=Karnataka, 33=Tamil Nadu, 27=Maharashtra
DEFAULT_STATE_CODES = "99,29,33,27"
FY_MONTH_PAIRS: list[tuple[int, int]] = [
    (2024, 4),
    (2024, 5),
    (2024, 6),
    (2024, 7),
    (2024, 8),
    (2024, 9),
    (2024, 10),
    (2024, 11),
    (2024, 12),
    (2025, 1),
    (2025, 2),
    (2025, 3),
]
EXPECTED_YEAR_MONTHS = [f"{y:04d}-{m:02d}" for y, m in FY_MONTH_PAIRS]

MONTH_NAME_MAP: dict[str, int] = {
    "january": 1, "jan": 1, "1": 1, "01": 1,
    "february": 2, "feb": 2, "2": 2, "02": 2,
    "march": 3, "mar": 3, "3": 3, "03": 3,
    "april": 4, "apr": 4, "4": 4, "04": 4,
    "may": 5, "5": 5, "05": 5,
    "june": 6, "jun": 6, "6": 6, "06": 6,
    "july": 7, "jul": 7, "7": 7, "07": 7,
    "august": 8, "aug": 8, "8": 8, "08": 8,
    "september": 9, "sep": 9, "sept": 9, "9": 9, "09": 9,
    "october": 10, "oct": 10, "10": 10,
    "november": 11, "nov": 11, "11": 11,
    "december": 12, "dec": 12, "12": 12,
}

RAW_JSON_FILENAME = "mospi_cpi_raw_2024_25.json"
LONG_CSV_FILENAME = "mospi_cpi_long_2024_25.csv"
SUMMARY_CSV_FILENAME = "cpi_monthly_summary_2024_25.csv"
SECTOR_CSV_FILENAME = "cpi_sector_breakdown_2024_25.csv"
ITEM_CSV_FILENAME = "cpi_tomato_onion_item_2024_25.csv"
GENERATED_OUTPUTS = {
    RAW_JSON_FILENAME,
    LONG_CSV_FILENAME,
    SUMMARY_CSV_FILENAME,
    SECTOR_CSV_FILENAME,
    ITEM_CSV_FILENAME,
}

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/125.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
}


def print_manual_download_guide(cpi_dir: Path) -> None:
    """Print exact browser steps for e-Sankhyiki if automated retrieval is blocked."""
    print(
        "\n=== Manual Fallback Instructions (e-Sankhyiki CPI Catalogue) ===\n"
        f"1. Open {ESANKHYIKI_CATALOGUE_URL}\n"
        "2. Select Product / Dataset: Consumer Price Index (CPI) — Base Year: 2012=100\n"
        "   (Important: choose Base 2012=100, NOT the 2024=100 base series).\n"
        "3. Apply filters:\n"
        "   - Year: 2024, 2025\n"
        "   - Month: April 2024 through March 2025\n"
        "   - State / UT: All India, Karnataka (plus optional Tamil Nadu / Maharashtra)\n"
        "   - Sector: Combined, Rural, Urban\n"
        "   - Group / Sub-Group: General (General-Overall), Consumer Food Price\n"
        "     (CFPI-Overall), Food and Beverages, and Vegetables\n"
        "4. Export/Download as CSV or XLSX and save the file inside:\n"
        f"   {cpi_dir}\n"
        "5. Re-run this script with:\n"
        "   python scripts/fetch_cpi_data.py --parse-local\n"
    )


def check_mospi_portals(session: requests.Session) -> None:
    """Check MoSPI and e-Sankhyiki CPI pages for direct file links vs SPA/API delivery."""
    for url in (ESANKHYIKI_CATALOGUE_URL, MOSPI_PRODUCT_URL):
        try:
            resp = session.get(url, timeout=(15, 25))
            links = re.findall(r'href=["\']([^"\']+)["\']', resp.text, flags=re.I)
            file_links = [
                lnk
                for lnk in dict.fromkeys(links)
                if any(ext in lnk.lower() for ext in (".csv", ".xlsx", ".xls", ".zip"))
            ]
            print(
                f"[PORTAL][{resp.status_code}] {url} "
                f"(html_bytes={len(resp.text)}, direct_data_links={len(file_links)})"
            )
        except requests.RequestException as exc:
            print(f"[PORTAL][WARN] Could not reach {url}: {type(exc).__name__}")


def _get_json_with_retry(
    session: requests.Session,
    url: str,
    params: dict[str, str],
    label: str,
) -> dict[str, Any]:
    """Perform a GET request returning parsed JSON with exponential backoff retries."""
    for attempt in range(1, 4):
        try:
            resp = session.get(url, params=params, timeout=(15, 45))
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                wait_s = 2 * attempt
                print(f"[MoSPI][retry {attempt}/3] {label} HTTP {resp.status_code}, sleeping {wait_s}s")
                time.sleep(wait_s)
                continue
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            if attempt < 3:
                wait_s = 2 * attempt
                print(f"[MoSPI][retry {attempt}/3] {label} ({type(exc).__name__}), sleeping {wait_s}s")
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"MoSPI API request failed for {label}: {exc}") from exc
    raise RuntimeError(f"MoSPI API request exhausted retries for {label}.")


def fetch_mospi_cpi_fy24_25(
    session: requests.Session,
    state_codes: str,
    raw_json_path: Path,
) -> list[dict[str, Any]]:
    """Fetch Base 2012=100 CPI data across all 12 FY 2024-25 months via MoSPI API."""
    all_records: list[dict[str, Any]] = []

    for year, month_code in FY_MONTH_PAIRS:
        page = 1
        total_pages = 1
        month_rows: list[dict[str, Any]] = []

        while page <= total_pages:
            params = {
                "base_year": "2012",
                "year": str(year),
                "month_code": str(month_code),
                "state_code": state_codes,
                "Format": "JSON",
                "limit": "200",
                "page": str(page),
            }
            label = f"{year:04d}-{month_code:02d} p{page}"
            payload = _get_json_with_retry(session, MOSPI_CPI_API_URL, params, label)
            data = payload.get("data", [])
            meta = payload.get("meta_data") or {}
            total_pages = int(meta.get("totalPages") or 1)
            month_rows.extend(data)
            page += 1
            if page <= total_pages:
                time.sleep(0.15)

        print(
            f"[MoSPI][200] {year:04d}-{month_code:02d} -> "
            f"records={len(month_rows)} pages={total_pages}"
        )
        all_records.extend(month_rows)
        time.sleep(0.15)

    raw_json_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    return all_records


def _find_local_cpi_file(cpi_dir: Path, explicit_arg: str | None) -> Path:
    """Locate an explicitly passed or user-downloaded CSV/XLSX file in data/raw/cpi/."""
    if explicit_arg:
        candidate = Path(explicit_arg)
        if not candidate.is_absolute():
            candidate = (
                Path.cwd() / candidate
                if (Path.cwd() / candidate).exists()
                else cpi_dir / candidate
            )
        if not candidate.exists():
            raise FileNotFoundError(f"Specified local CPI file not found: {candidate}")
        return candidate

    candidates = sorted(
        p
        for p in cpi_dir.iterdir()
        if p.is_file()
        and p.suffix.lower() in {".csv", ".xlsx", ".xls"}
        and p.name not in GENERATED_OUTPUTS
    )
    if not candidates:
        raise FileNotFoundError(
            f"No user-downloaded CSV/XLSX CPI file found under {cpi_dir}."
        )
    return candidates[0]


def parse_local_cpi_files(cpi_dir: Path, explicit_arg: str | None = None) -> pd.DataFrame:
    """Read and standardize column names from a local MoSPI/e-Sankhyiki CSV or Excel file."""
    file_path = _find_local_cpi_file(cpi_dir, explicit_arg)
    print(f"[LOCAL] Parsing {file_path}")

    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(file_path)
    elif suffix in {".xlsx", ".xls"}:
        try:
            df = pd.read_excel(file_path)
        except ImportError as exc:
            pkg = "openpyxl" if suffix == ".xlsx" else "xlrd"
            raise RuntimeError(
                f"Reading {file_path.name} requires '{pkg}'. Install it with: pip install {pkg}"
            ) from exc
    else:
        raise ValueError(f"Unsupported file format: {file_path.suffix}")

    alias_map = {
        "baseyear": "baseyear",
        "base_year": "baseyear",
        "base year": "baseyear",
        "year": "year",
        "month": "month",
        "month_name": "month",
        "year_month": "year_month",
        "state": "state",
        "state_name": "state",
        "state/ut": "state",
        "state_ut": "state",
        "sector": "sector",
        "group": "group",
        "group_name": "group",
        "subgroup": "subgroup",
        "sub_group": "subgroup",
        "sub-group": "subgroup",
        "description": "subgroup",
        "index": "index",
        "cpi_index": "index",
        "inflation": "inflation",
        "inflation_yoy_pct": "inflation",
        "yoy_inflation": "inflation",
        "status": "status",
    }

    renamed: dict[str, str] = {}
    for col in df.columns:
        norm_key = str(col).strip().lower()
        if norm_key in alias_map and alias_map[norm_key] not in renamed.values():
            renamed[col] = alias_map[norm_key]
    return df.rename(columns=renamed)


def _parse_month_num(val: Any) -> int | None:
    if pd.isna(val):
        return None
    s = str(val).strip().lower()
    if s in MONTH_NAME_MAP:
        return MONTH_NAME_MAP[s]
    try:
        num = int(float(s))
        return num if 1 <= num <= 12 else None
    except ValueError:
        return None


def _normalize_state_name(val: Any) -> str:
    s = str(val).strip()
    if s.lower() in {"all-india", "all india", "india"}:
        return "All India"
    return s


def normalize_cpi_long_df(df: pd.DataFrame) -> pd.DataFrame:
    """Filter Base 2012=100 FY 2024-25 CPI records and deduplicate without imputation."""
    work = df.copy()

    if "baseyear" in work.columns:
        work["baseyear"] = work["baseyear"].astype(str).str.strip()
        work = work[work["baseyear"].str.startswith("2012")].copy()
    else:
        work["baseyear"] = "2012"

    if "year_month" not in work.columns or work["year_month"].isna().all():
        if not {"year", "month"}.issubset(work.columns):
            raise RuntimeError("Input CPI data must contain either 'year_month' or ('year', 'month').")
        years = pd.to_numeric(work["year"], errors="coerce")
        months = work["month"].map(_parse_month_num)
        valid_ym = years.notna() & months.notna()
        work = work[valid_ym].copy()
        work["year"] = years[valid_ym].astype(int)
        month_ints = months[valid_ym].astype(int)
        work["year_month"] = [
            f"{y:04d}-{m:02d}" for y, m in zip(work["year"], month_ints)
        ]
    else:
        work["year_month"] = work["year_month"].astype(str).str.strip().str.slice(0, 7)

    work = work[
        (work["year_month"] >= "2024-04") & (work["year_month"] <= "2025-03")
    ].copy()

    for col in ("state", "sector", "group", "subgroup"):
        if col not in work.columns:
            work[col] = pd.NA
        else:
            work[col] = work[col].astype(str).str.strip()

    work["state"] = work["state"].map(_normalize_state_name)

    if "inflation_yoy_pct" in work.columns:
        yoy_src = work["inflation_yoy_pct"]
    elif "inflation" in work.columns:
        yoy_src = work["inflation"]
    else:
        yoy_src = pd.Series(pd.NA, index=work.index)

    work["index"] = pd.to_numeric(work.get("index"), errors="coerce")
    work["inflation_yoy_pct"] = pd.to_numeric(yoy_src, errors="coerce")

    if "year" not in work.columns:
        work["year"] = work["year_month"].str.slice(0, 4).astype(int)
    if "month" not in work.columns:
        work["month"] = work["year_month"]
    if "status" not in work.columns:
        work["status"] = pd.NA

    cols = [
        "year_month",
        "baseyear",
        "year",
        "month",
        "state",
        "sector",
        "group",
        "subgroup",
        "index",
        "inflation_yoy_pct",
        "status",
    ]
    work = work[cols].drop_duplicates()
    work = work.drop_duplicates(
        subset=["year_month", "state", "sector", "group", "subgroup"], keep="first"
    )
    work = work.sort_values(
        ["year_month", "state", "sector", "group", "subgroup"], kind="mergesort"
    ).reset_index(drop=True)
    return work


def _extract_series_map(
    df: pd.DataFrame,
    state: str,
    sector: str,
    subgroup: str,
    value_col: str,
) -> dict[str, float]:
    """Lookup year_month -> value for an exact (state, sector, subgroup) slice."""
    sub = df[
        (df["state"] == state)
        & (df["sector"] == sector)
        & (df["subgroup"] == subgroup)
    ]
    result: dict[str, float] = {}
    for _, row in sub.iterrows():
        val = row[value_col]
        if pd.notna(val):
            result[str(row["year_month"])] = float(val)
    return result


def _next_year_month(ym: str) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    return f"{y + 1:04d}-01" if m == 12 else f"{y:04d}-{m + 1:02d}"


def _compute_strict_mom_pct(series: pd.Series, year_months: list[str]) -> pd.Series:
    """Compute MoM % strictly across consecutive calendar months without filling gaps."""
    out: list[float] = [float("nan")] * len(year_months)
    vals = series.tolist()
    for i in range(1, len(year_months)):
        if (
            year_months[i] == _next_year_month(year_months[i - 1])
            and pd.notna(vals[i])
            and pd.notna(vals[i - 1])
            and vals[i - 1] != 0
        ):
            out[i] = round(((float(vals[i]) / float(vals[i - 1])) - 1.0) * 100.0, 4)
    return pd.Series(out, index=series.index, dtype="float64")


def build_monthly_summary_table(long_df: pd.DataFrame) -> pd.DataFrame:
    """Build the Combined-sector monthly summary table with index, YoY %, and MoM %."""
    comb = long_df[long_df["sector"] == "Combined"].copy()
    months = sorted(comb["year_month"].dropna().unique().tolist())
    summary = pd.DataFrame({"year_month": months})

    series_specs = [
        ("national_cpi_general", "All India", "General-Overall"),
        ("national_cpi_cfpi", "All India", "Consumer Food Price-Overall"),
        ("national_cpi_food_beverages", "All India", "Food and Beverages-Overall"),
        ("national_cpi_vegetables", "All India", "Vegetables"),
        ("karnataka_cpi_general", "Karnataka", "General-Overall"),
        ("karnataka_cpi_food_beverages", "Karnataka", "Food and Beverages-Overall"),
        ("karnataka_cpi_vegetables", "Karnataka", "Vegetables"),
        ("tamil_nadu_cpi_general", "Tamil Nadu", "General-Overall"),
        ("tamil_nadu_cpi_vegetables", "Tamil Nadu", "Vegetables"),
        ("maharashtra_cpi_general", "Maharashtra", "General-Overall"),
        ("maharashtra_cpi_vegetables", "Maharashtra", "Vegetables"),
    ]
    for col_name, st, sg in series_specs:
        mapping = _extract_series_map(comb, st, "Combined", sg, "index")
        summary[col_name] = summary["year_month"].map(mapping)

    yoy_specs = [
        ("national_cpi_general_yoy_pct", "All India", "General-Overall"),
        ("national_cpi_cfpi_yoy_pct", "All India", "Consumer Food Price-Overall"),
        ("national_cpi_vegetables_yoy_pct", "All India", "Vegetables"),
        ("karnataka_cpi_general_yoy_pct", "Karnataka", "General-Overall"),
        ("karnataka_cpi_vegetables_yoy_pct", "Karnataka", "Vegetables"),
        ("tamil_nadu_cpi_general_yoy_pct", "Tamil Nadu", "General-Overall"),
        ("maharashtra_cpi_general_yoy_pct", "Maharashtra", "General-Overall"),
    ]
    for col_name, st, sg in yoy_specs:
        mapping = _extract_series_map(comb, st, "Combined", sg, "inflation_yoy_pct")
        summary[col_name] = summary["year_month"].map(mapping)

    mom_targets = [
        ("national_cpi_general", "national_cpi_general_mom_pct"),
        ("national_cpi_cfpi", "national_cpi_cfpi_mom_pct"),
        ("national_cpi_vegetables", "national_cpi_vegetables_mom_pct"),
        ("karnataka_cpi_general", "karnataka_cpi_general_mom_pct"),
        ("karnataka_cpi_vegetables", "karnataka_cpi_vegetables_mom_pct"),
    ]
    for src_col, mom_col in mom_targets:
        summary[mom_col] = _compute_strict_mom_pct(summary[src_col], months)

    return summary


def build_sector_breakdown_table(long_df: pd.DataFrame) -> pd.DataFrame:
    """Build Rural / Urban / Combined monthly table for National, KA, TN, and MH."""
    months = sorted(long_df["year_month"].dropna().unique().tolist())
    sectors = [
        s for s in ("Combined", "Rural", "Urban") if s in set(long_df["sector"].unique())
    ]

    records: list[dict[str, Any]] = []
    targets = [
        ("national_cpi_general", "All India", "General-Overall"),
        ("national_cpi_cfpi", "All India", "Consumer Food Price-Overall"),
        ("national_cpi_vegetables", "All India", "Vegetables"),
        ("karnataka_cpi_general", "Karnataka", "General-Overall"),
        ("karnataka_cpi_vegetables", "Karnataka", "Vegetables"),
        ("tamil_nadu_cpi_general", "Tamil Nadu", "General-Overall"),
        ("tamil_nadu_cpi_vegetables", "Tamil Nadu", "Vegetables"),
        ("maharashtra_cpi_general", "Maharashtra", "General-Overall"),
        ("maharashtra_cpi_vegetables", "Maharashtra", "Vegetables"),
    ]

    lookup: dict[tuple[str, str, str, str], tuple[float | None, float | None]] = {}
    for _, row in long_df.iterrows():
        key = (
            str(row["year_month"]),
            str(row["state"]),
            str(row["sector"]),
            str(row["subgroup"]),
        )
        idx_val = float(row["index"]) if pd.notna(row["index"]) else None
        yoy_val = (
            float(row["inflation_yoy_pct"])
            if pd.notna(row["inflation_yoy_pct"])
            else None
        )
        lookup[key] = (idx_val, yoy_val)

    for ym in months:
        for sec in sectors:
            rec: dict[str, Any] = {"year_month": ym, "sector": sec}
            for col_prefix, st, sg in targets:
                idx_val, yoy_val = lookup.get((ym, st, sec, sg), (None, None))
                rec[col_prefix] = idx_val
                rec[f"{col_prefix}_yoy_pct"] = yoy_val
            records.append(rec)

    return pd.DataFrame(records)


def print_cpi_coverage_summary(
    long_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    sector_df: pd.DataFrame,
    saved_paths: list[Path],
    workspace_root: Path,
) -> None:
    """Print saved CSV inventory, series coverage matrix, and Combined monthly table."""
    print("\n=== Saved CPI CSV Inventory ===")
    for p in saved_paths:
        df = pd.read_csv(p)
        rel = p.relative_to(workspace_root).as_posix()
        yms = df["year_month"].dropna().astype(str)
        ym_range = f"{yms.min()} .. {yms.max()} ({yms.nunique()} months)" if not yms.empty else "N/A"
        null_counts = {c: int(n) for c, n in df.isna().sum().items() if int(n) > 0}
        print(f"- {rel}: rows={len(df)}, range={ym_range}, missing_cols={null_counts or 'None (0)'}")

    print("\n=== Series Coverage Across Sectors (FY 2024-25: 12 Expected Months) ===")
    coverage_checks = [
        ("All India — General (General-Overall)", "All India", "General-Overall"),
        ("All India — CFPI (Consumer Food Price-Overall)", "All India", "Consumer Food Price-Overall"),
        ("All India — Food & Beverages-Overall", "All India", "Food and Beverages-Overall"),
        ("All India — Vegetables", "All India", "Vegetables"),
        ("Karnataka — General (General-Overall)", "Karnataka", "General-Overall"),
        ("Karnataka — Food & Beverages-Overall", "Karnataka", "Food and Beverages-Overall"),
        ("Karnataka — Vegetables", "Karnataka", "Vegetables"),
        ("Tamil Nadu — General (General-Overall)", "Tamil Nadu", "General-Overall"),
        ("Tamil Nadu — Vegetables", "Tamil Nadu", "Vegetables"),
        ("Maharashtra — General (General-Overall)", "Maharashtra", "General-Overall"),
        ("Maharashtra — Vegetables", "Maharashtra", "Vegetables"),
    ]
    for label, st, sg in coverage_checks:
        parts: list[str] = []
        for sec in ("Combined", "Rural", "Urban"):
            sub = long_df[
                (long_df["state"] == st)
                & (long_df["sector"] == sec)
                & (long_df["subgroup"] == sg)
                & (long_df["index"].notna())
            ]
            got = set(sub["year_month"].astype(str))
            missing = [ym for ym in EXPECTED_YEAR_MONTHS if ym not in got]
            if not missing:
                parts.append(f"{sec}: 12/12")
            elif len(missing) == len(EXPECTED_YEAR_MONTHS):
                parts.append(f"{sec}: 0/12 (not published)")
            else:
                parts.append(f"{sec}: {len(got)}/12 (missing: {','.join(missing)})")
        print(f"  {label:<50s} | " + " | ".join(parts))

    print("\n=== Combined CPI Monthly Table (Base 2012=100) ===")
    display_cols = [
        "year_month",
        "national_cpi_general",
        "national_cpi_cfpi",
        "national_cpi_vegetables",
        "karnataka_cpi_general",
        "karnataka_cpi_vegetables",
        "national_cpi_general_yoy_pct",
        "national_cpi_vegetables_yoy_pct",
        "karnataka_cpi_general_yoy_pct",
        "karnataka_cpi_vegetables_yoy_pct",
    ]
    present_cols = [c for c in display_cols if c in summary_df.columns]
    print(summary_df[present_cols].to_string(index=False))

    print("\nNotes:")
    print("- MoSPI does not publish state-level Consumer Food Price Index (CFPI); Karnataka Food & Beverages + Vegetables are included instead.")
    print("- 2024-04 month-over-month (MoM %) values are NaN because April 2024 is the start of the downloaded FY 2024-25 series (March 2024 is outside the window).")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch and standardize FY 2024-25 Base 2012=100 MoSPI CPI data."
    )
    parser.add_argument(
        "--parse-local",
        nargs="?",
        const="",
        default=None,
        help="Parse an already-downloaded CSV/XLSX CPI file in data/raw/cpi/ instead of calling the API.",
    )
    parser.add_argument(
        "--skip-portal-check",
        action="store_true",
        help="Skip probing the e-Sankhyiki and MoSPI web pages before querying the API.",
    )
    parser.add_argument(
        "--states",
        default=DEFAULT_STATE_CODES,
        help=f"Comma-separated MoSPI state codes (default: {DEFAULT_STATE_CODES}).",
    )
    parser.add_argument(
        "--items-only",
        action="store_true",
        help="Fetch only Tomato and Onion item-level CPI (Base 2012=100) from getItemIndex.",
    )
    return parser.parse_args(argv)


def fetch_mospi_item_cpi_fy24_25(
    session: requests.Session,
    cpi_dir: Path,
) -> pd.DataFrame:
    """Fetch Base 2012=100 item-level monthly CPI for Tomato and Onion."""
    item_rows: list[dict[str, Any]] = []

    for year, month_code in FY_MONTH_PAIRS:
        page = 1
        total_pages = 1
        month_matches: dict[str, dict[str, Any]] = {}

        while page <= total_pages:
            params = {
                "base_year": "2012",
                "year": str(year),
                "month_code": str(month_code),
                "Format": "JSON",
                "limit": "200",
                "page": str(page),
            }
            label = f"item {year:04d}-{month_code:02d} p{page}"
            payload = _get_json_with_retry(session, MOSPI_CPI_ITEM_API_URL, params, label)
            data = payload.get("data", [])
            meta = payload.get("meta_data") or {}
            total_pages = int(meta.get("totalPages") or 1)
            for rec in data:
                item_name = str(rec.get("item") or "").strip()
                if item_name in {"Tomato", "Onion"}:
                    month_matches[item_name] = rec
            page += 1
            if page <= total_pages:
                time.sleep(0.15)

        ym = f"{year:04d}-{month_code:02d}"
        tom = month_matches.get("Tomato", {})
        oni = month_matches.get("Onion", {})
        item_rows.append(
            {
                "year_month": ym,
                "tomato_cpi_index": pd.to_numeric(tom.get("index"), errors="coerce"),
                "tomato_cpi_yoy_pct": pd.to_numeric(tom.get("inflation"), errors="coerce"),
                "onion_cpi_index": pd.to_numeric(oni.get("index"), errors="coerce"),
                "onion_cpi_yoy_pct": pd.to_numeric(oni.get("inflation"), errors="coerce"),
                "baseyear": str(tom.get("baseyear") or oni.get("baseyear") or "2012").strip(),
                "status": str(tom.get("status") or oni.get("status") or "").strip(),
            }
        )
        print(
            f"[MoSPI-Item][200] {ym} -> Tomato={tom.get('index')} (YoY {tom.get('inflation')}%), "
            f"Onion={oni.get('index')} (YoY {oni.get('inflation')}%)"
        )
        time.sleep(0.15)

    item_df = pd.DataFrame(item_rows).sort_values("year_month", kind="mergesort").reset_index(drop=True)
    months = item_df["year_month"].tolist()
    item_df["tomato_cpi_mom_pct"] = _compute_strict_mom_pct(item_df["tomato_cpi_index"], months)
    item_df["onion_cpi_mom_pct"] = _compute_strict_mom_pct(item_df["onion_cpi_index"], months)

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
    item_df = item_df[cols]
    out_path = cpi_dir / ITEM_CSV_FILENAME
    item_df.to_csv(out_path, index=False)
    print(f"\nSaved {out_path.name} -> rows={len(item_df)}")
    return item_df


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    workspace_root = Path(__file__).resolve().parent.parent
    cpi_dir = workspace_root / "data" / "raw" / "cpi"
    cpi_dir.mkdir(parents=True, exist_ok=True)

    if args.items_only:
        session = requests.Session()
        session.headers.update(HTTP_HEADERS)
        fetch_mospi_item_cpi_fy24_25(session=session, cpi_dir=cpi_dir)
        return 0

    if args.parse_local is not None:
        raw_df = parse_local_cpi_files(
            cpi_dir, explicit_arg=args.parse_local or None
        )
    else:
        session = requests.Session()
        session.headers.update(HTTP_HEADERS)

        if not args.skip_portal_check:
            check_mospi_portals(session)

        raw_json_path = cpi_dir / RAW_JSON_FILENAME
        try:
            records = fetch_mospi_cpi_fy24_25(
                session=session,
                state_codes=args.states,
                raw_json_path=raw_json_path,
            )
        except Exception as exc:
            print(f"\n[ERROR] Automated MoSPI API retrieval failed: {exc}")
            print_manual_download_guide(cpi_dir)
            return 1

        if not records:
            print("\n[ERROR] MoSPI CPI API returned 0 records.")
            print_manual_download_guide(cpi_dir)
            return 1

        raw_df = pd.DataFrame(records)

    long_df = normalize_cpi_long_df(raw_df)
    summary_df = build_monthly_summary_table(long_df)
    sector_df = build_sector_breakdown_table(long_df)

    long_path = cpi_dir / LONG_CSV_FILENAME
    summary_path = cpi_dir / SUMMARY_CSV_FILENAME
    sector_path = cpi_dir / SECTOR_CSV_FILENAME

    long_df.to_csv(long_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    sector_df.to_csv(sector_path, index=False)

    print_cpi_coverage_summary(
        long_df=long_df,
        summary_df=summary_df,
        sector_df=sector_df,
        saved_paths=[long_path, summary_path, sector_path],
        workspace_root=workspace_root,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

