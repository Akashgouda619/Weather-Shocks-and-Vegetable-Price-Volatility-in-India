"""FastAPI service & Web UI server for Multimodal Onion & Tomato Grading and Forecasting."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import sys
import time
from typing import Any, Optional

import cv2
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agmark_classifier import grade_onion_batch
from src.detection import annotate_detections, detect_and_measure, validate_commodity_image
from src.market_analytics import (
    SUPPORTED_MANDIS,
    MandiPricePredictor,
    compute_batch_recommendation,
)
from src.tomato_classifier import grade_tomato_batch

WEB_DIR = ROOT / "web"
DATASETS_DIR = ROOT / "datasets"
PROCESSED_DIR = ROOT / "data" / "processed"
OUTPUTS_DIR = ROOT / "outputs"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

app = FastAPI(
    title="Multimodal Onion & Tomato Quality Grading & Mandi Forecast Platform",
    version="2.1.0",
)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

_PREDICTOR = MandiPricePredictor(workspace_root=ROOT)
_ECONOMICS_CACHE: dict[str, Any] | None = None
_DATASETS_CACHE: dict[str, Any] | None = None


def _serialize_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{k: v for k, v in it.items() if k != "contour"} for it in items]


def _get_sample_dirs(commodity: str) -> list[Path]:
    if commodity == "onion":
        return [
            DATASETS_DIR / "onion_grading" / "test" / "images",
            DATASETS_DIR / "onion_grading" / "valid" / "images",
        ]
    return [
        DATASETS_DIR / "tomato_ripeness" / "unified" / "u_defects" / "test" / "images",
        DATASETS_DIR / "tomato_ripeness" / "unified" / "u_extra" / "test" / "images",
        DATASETS_DIR / "tomato_ripeness" / "unified" / "u_conveyor" / "valid" / "images",
    ]


def _list_sample_files(commodity: str, limit: int = 10) -> list[Path]:
    found: list[Path] = []
    seen: set[str] = set()
    for sdir in _get_sample_dirs(commodity):
        if sdir.is_dir():
            for p in sorted(sdir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS and p.name not in seen:
                    seen.add(p.name)
                    found.append(p)
                    if len(found) >= limit:
                        return found
    return found


def _resolve_sample_file(commodity: str, filename: str) -> Path:
    safe_name = Path(filename).name
    for sdir in _get_sample_dirs(commodity):
        cand = sdir / safe_name
        if cand.is_file():
            return cand
    raise HTTPException(status_code=404, detail=f"Sample image not found: {safe_name}")


SAMPLE_SCENARIO_LABELS: dict[str, list[str]] = {
    "tomato": [
        "Sample #1 · Mixed Ripeness Batch",
        "Sample #2 · Severe Rot Check",
        "Sample #3 · Export Grade A",
        "Sample #4 · Dense Crate Batch",
        "Sample #5 · Turning & Half-Ripe",
        "Sample #6 · Over-Ripe Risk Lot",
        "Sample #7 · Field Harvest Mix",
        "Sample #8 · Sorting Belt Sample",
    ],
    "onion": [
        "Sample #1 · Export Grade A",
        "Sample #2 · Mixed Bulb Sizes",
        "Sample #3 · Surface Blemish Check",
        "Sample #4 · Bulk Mandi Lot",
        "Sample #5 · Storage Quality Check",
        "Sample #6 · Small/Undersized Mix",
        "Sample #7 · Post-Harvest Batch",
        "Sample #8 · Commercial Grade Mix",
    ],
}


def _build_decision_trace(commodity: str, item: dict[str, Any]) -> str:
    diam = float(item.get("max_diameter", 0.0))
    grade = str(item.get("grade", "Grade B"))
    if commodity == "onion":
        hsv = item.get("hsv_metrics") or {}
        rot_p = float(hsv.get("rot_pct", 0.0))
        spr_p = float(hsv.get("sprout_pct", 0.0))
        return (
            f"Size Vote: {item.get('diameter_grade', 'N/A')} ({diam:.1f} mm) + "
            f"Model Vote: {item.get('model_grade', 'N/A')} ({item.get('model_class', 'Class 1')}) + "
            f"HSV Vote: {item.get('hsv_grade', 'Grade A')} (Rot {rot_p:.1f}%, Sprout {spr_p:.1f}%) "
            f"➔ Final: {grade} ({int(round(float(item.get('price_multiplier', 0))*100))}%)"
        )
    rip = str(item.get("ripeness_class", "ripe"))
    conf = float(item.get("model_confidence", 0.0)) * 100.0
    return (
        f"Stage-2 Ripeness: {rip} ({conf:.1f}%) + "
        f"Size Measure: {diam:.1f} mm ({item.get('tier_note', '')}) "
        f"➔ Final: {grade} ({int(round(float(item.get('price_multiplier', 0))*100))}%)"
    )


def _run_grading_pipeline(
    image_bgr: np.ndarray,
    commodity: str,
    mandi: str,
    reference_diameter_mm: Optional[float],
) -> dict[str, Any]:
    t0 = time.perf_counter()
    detections, det_meta = detect_and_measure(
        image_bgr=image_bgr,
        commodity=commodity,
        reference_diameter_mm=reference_diameter_mm,
    )
    validation = validate_commodity_image(
        image_bgr=image_bgr,
        commodity=commodity,
        detections=detections,
        backend=str(det_meta.get("backend", "")),
    )

    if not validation["is_valid"]:
        cv_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        t1 = time.perf_counter()
        forecast = _PREDICTOR.get_forecast(commodity=commodity, mandi=mandi, horizon_days=14)
        forecast_ms = round((time.perf_counter() - t1) * 1000.0, 1)
        ok_orig, enc_orig = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        orig_b64 = base64.b64encode(enc_orig.tobytes()).decode("ascii") if ok_orig else ""
        return {
            "commodity": commodity,
            "mandi": mandi,
            "validation": validation,
            "detection_meta": det_meta,
            "grading_summary": {"commodity": commodity, "total_items": 0, "summary_grade": "N/A"},
            "items": [],
            "recommendation": {
                "action": validation["message"],
                "override_triggered": True,
                "override_reason": validation["message"],
            },
            "forecast_summary": {
                "current_modal_price_kg": forecast["current_modal_price_kg"],
                "forecast_7d_price_kg": forecast["forecast_7d_price_kg"],
                "expected_7d_change_pct": forecast["expected_7d_change_pct"],
                "market_trend": forecast["market_trend"],
            },
            "telemetry": {
                "cv_ms": cv_ms,
                "forecast_ms": forecast_ms,
                "total_ms": round(cv_ms + forecast_ms, 1),
                "px_per_mm": det_meta.get("px_per_mm", 0.0),
                "calibration_mode": det_meta.get("calibration_mode", "estimated"),
            },
            "original_image_b64": orig_b64,
            "annotated_image_b64": orig_b64,
        }

    grading = grade_onion_batch(detections) if commodity == "onion" else grade_tomato_batch(detections)
    cv_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    t1 = time.perf_counter()
    forecast = _PREDICTOR.get_forecast(commodity=commodity, mandi=mandi, horizon_days=14)
    recommendation = compute_batch_recommendation(commodity, grading, forecast)
    forecast_ms = round((time.perf_counter() - t1) * 1000.0, 1)

    modal_kg = float(forecast["current_modal_price_kg"])
    for it in grading["items"]:
        it["decision_trace"] = _build_decision_trace(commodity, it)
        it["item_price_kg"] = round(modal_kg * float(it.get("price_multiplier", 0.0)), 2)

    annotated_bgr = annotate_detections(image_bgr, grading["items"])
    ok_orig, enc_orig = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    ok_ann, enc_ann = cv2.imencode(".jpg", annotated_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])

    return {
        "commodity": commodity,
        "mandi": mandi,
        "validation": validation,
        "detection_meta": det_meta,
        "grading_summary": {k: v for k, v in grading.items() if k != "items"},
        "items": _serialize_items(grading["items"]),
        "recommendation": recommendation,
        "forecast_summary": {
            "current_modal_price_kg": forecast["current_modal_price_kg"],
            "forecast_7d_price_kg": forecast["forecast_7d_price_kg"],
            "expected_7d_change_pct": forecast["expected_7d_change_pct"],
            "market_trend": forecast["market_trend"],
        },
        "telemetry": {
            "cv_ms": cv_ms,
            "forecast_ms": forecast_ms,
            "total_ms": round(cv_ms + forecast_ms, 1),
            "px_per_mm": det_meta.get("px_per_mm", 0.0),
            "calibration_mode": det_meta.get("calibration_mode", "estimated"),
        },
        "original_image_b64": base64.b64encode(enc_orig.tobytes()).decode("ascii") if ok_orig else "",
        "annotated_image_b64": base64.b64encode(enc_ann.tobytes()).decode("ascii") if ok_ann else "",
    }


def _clean_records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return json.loads(df.to_json(orient="records"))


@app.get("/")
def serve_frontend() -> FileResponse:
    index_path = WEB_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Web UI not found.")
    return FileResponse(str(index_path))


@app.get("/health")
def health_check() -> dict[str, Any]:
    return {
        "status": "ok",
        "commodities": ["onion", "tomato"],
        "mandis": list(SUPPORTED_MANDIS.keys()),
    }


@app.get("/market_trends")
def market_trends(
    commodity: str = Query("onion", description="Commodity name: 'onion' or 'tomato'"),
    mandi: str = Query("Bengaluru", description="Karnataka mandi or Lasalgaon benchmark"),
    horizon_days: int = Query(14, ge=1, le=30),
) -> dict[str, Any]:
    comm = commodity.strip().lower()
    if comm not in ("onion", "tomato"):
        raise HTTPException(status_code=400, detail="commodity must be 'onion' or 'tomato'")
    return _PREDICTOR.get_forecast(commodity=comm, mandi=mandi, horizon_days=horizon_days)


@app.post("/grade_image")
async def grade_image(
    file: UploadFile = File(...),
    commodity: str = Query("onion", description="Commodity name: 'onion' or 'tomato'"),
    mandi: str = Query("Bengaluru", description="Karnataka mandi for valuation"),
    reference_diameter_mm: Optional[float] = Query(
        None,
        description="Optional calibration object diameter in mm (e.g., Rs 5 coin = 23.0)",
    ),
) -> dict[str, Any]:
    comm = commodity.strip().lower()
    if comm not in ("onion", "tomato"):
        raise HTTPException(status_code=400, detail="commodity must be 'onion' or 'tomato'")

    raw_bytes = await file.read()
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(status_code=400, detail="Uploaded file could not be decoded as an image.")

    return _run_grading_pipeline(image_bgr, comm, mandi, reference_diameter_mm)


@app.get("/api/samples/{commodity}")
def list_samples(commodity: str) -> dict[str, Any]:
    comm = commodity.strip().lower()
    if comm not in ("onion", "tomato"):
        raise HTTPException(status_code=400, detail="commodity must be 'onion' or 'tomato'")
    files = _list_sample_files(comm, limit=8)
    labels = SAMPLE_SCENARIO_LABELS.get(comm, [])
    return {
        "commodity": comm,
        "samples": [
            {
                "filename": p.name,
                "label": labels[idx] if idx < len(labels) else f"Sample #{idx + 1}",
                "url": f"/api/sample_image/{comm}/{p.name}",
            }
            for idx, p in enumerate(files)
        ],
    }


@app.get("/api/sample_image/{commodity}/{filename}")
def get_sample_image(commodity: str, filename: str) -> FileResponse:
    comm = commodity.strip().lower()
    if comm not in ("onion", "tomato"):
        raise HTTPException(status_code=400, detail="Invalid commodity")
    path = _resolve_sample_file(comm, filename)
    return FileResponse(str(path))


@app.post("/api/grade_sample")
def grade_sample(
    commodity: str = Query("onion"),
    filename: str = Query(...),
    mandi: str = Query("Bengaluru"),
    reference_diameter_mm: Optional[float] = Query(None),
) -> dict[str, Any]:
    comm = commodity.strip().lower()
    if comm not in ("onion", "tomato"):
        raise HTTPException(status_code=400, detail="commodity must be 'onion' or 'tomato'")
    path = _resolve_sample_file(comm, filename)
    image_bgr = cv2.imread(str(path))
    if image_bgr is None:
        raise HTTPException(status_code=500, detail="Failed to read sample image.")
    return _run_grading_pipeline(image_bgr, comm, mandi, reference_diameter_mm)


@app.get("/api/economics")
def get_economics_data() -> dict[str, Any]:
    """Return cached 10-year (2016-2025) Karnataka weekly volatility, Spearman, CPI, and ML metrics."""
    global _ECONOMICS_CACHE
    if _ECONOMICS_CACHE is not None:
        return _ECONOMICS_CACHE

    weekly = pd.read_csv(PROCESSED_DIR / "master_weekly_ka_2016_2025.csv")
    monthly = pd.read_csv(PROCESSED_DIR / "master_monthly_ka_2016_2025.csv")
    eda = pd.read_csv(OUTPUTS_DIR / "eda_commodity_comparison.csv")
    spearman = pd.read_csv(OUTPUTS_DIR / "weather_lag_correlations.csv")
    shock = pd.read_csv(OUTPUTS_DIR / "shock_vs_normal_comparison.csv")
    metrics = pd.read_csv(OUTPUTS_DIR / "forecast_metrics.csv")
    summary = json.loads((OUTPUTS_DIR / "analysis_summary.json").read_text(encoding="utf-8"))

    weekly_series = {}
    for comm in ("Tomato", "Onion"):
        w_sub = weekly[weekly["commodity"] == comm][["week_end", "modal_price_mean", "volatility_4w_cv"]]
        weekly_series[comm] = _clean_records(w_sub)

    w_weather = weekly[weekly["commodity"] == "Tomato"][
        ["week_end", "rainfall_zscore", "temp_max_zscore", "rainfall_anomaly_mm", "temp_max_anomaly_c"]
    ]

    _ECONOMICS_CACHE = {
        "summary": summary,
        "eda": _clean_records(eda),
        "weekly": weekly_series,
        "weather_timeline": _clean_records(w_weather),
        "spearman": _clean_records(spearman),
        "shock_vs_normal": _clean_records(shock),
        "forecast_metrics": _clean_records(metrics),
    }
    return _ECONOMICS_CACHE


@app.get("/api/datasets")
def get_datasets_inventory() -> dict[str, Any]:
    """Return verified disk split counts and sample URLs from local datasets/."""
    global _DATASETS_CACHE
    if _DATASETS_CACHE is not None:
        return _DATASETS_CACHE

    inventory: list[dict[str, Any]] = []
    if DATASETS_DIR.exists():
        for yaml_path in sorted(DATASETS_DIR.rglob("data.yaml")):
            base = yaml_path.parent
            data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
            counts = {}
            for split in ("train", "val", "test"):
                rel = data.get(split)
                if rel:
                    sdir = (base / rel).resolve()
                    counts[split] = (
                        sum(1 for p in sdir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
                        if sdir.exists()
                        else 0
                    )
                else:
                    counts[split] = 0
            raw_names = data.get("names", [])
            names = (
                [str(raw_names[k]) for k in sorted(raw_names.keys(), key=lambda x: int(x))]
                if isinstance(raw_names, dict)
                else [str(n) for n in raw_names]
            )
            inventory.append(
                {
                    "dataset": f"{base.parent.name}/{base.name}" if base.parent != DATASETS_DIR else base.name,
                    "train": counts["train"],
                    "val": counts["val"],
                    "test": counts["test"],
                    "total": sum(counts.values()),
                    "classes": names,
                }
            )

        cls_dir = DATASETS_DIR / "tomato_ripeness" / "cls_tomato"
        if cls_dir.is_dir():
            c_counts = {
                s: sum(1 for p in (cls_dir / s).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
                if (cls_dir / s).is_dir()
                else 0
                for s in ("train", "val", "test")
            }
            cls_names = (
                sorted([p.name for p in (cls_dir / "train").iterdir() if p.is_dir()])
                if (cls_dir / "train").is_dir()
                else []
            )
            inventory.append(
                {
                    "dataset": "tomato_ripeness/cls_tomato (crops)",
                    "train": c_counts["train"],
                    "val": c_counts["val"],
                    "test": c_counts["test"],
                    "total": sum(c_counts.values()),
                    "classes": cls_names,
                }
            )

    _DATASETS_CACHE = {
        "inventory": inventory,
        "onion_samples": [
            {"filename": p.name, "url": f"/api/sample_image/onion/{p.name}"}
            for p in _list_sample_files("onion", limit=4)
        ],
        "tomato_samples": [
            {"filename": p.name, "url": f"/api/sample_image/tomato/{p.name}"}
            for p in _list_sample_files("tomato", limit=4)
        ],
    }
    return _DATASETS_CACHE
