"""Unified Multimodal Onion & Tomato CV Grading + Karnataka Mandi Price Forecast Platform."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import cv2
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.agmark_classifier import grade_onion_batch
from src.detection import annotate_detections, detect_and_measure
from src.market_analytics import (
    SUPPORTED_MANDIS,
    MandiPricePredictor,
    compute_batch_recommendation,
)
from src.tomato_classifier import grade_tomato_batch

DATASETS_DIR = ROOT / "datasets"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

st.set_page_config(
    page_title="Multimodal Onion & Tomato CV Grading & Karnataka Mandi Forecasting",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp { background-color: #f8f9fa; color: #1f2937; }
        .block-container { padding-top: 1.3rem; padding-bottom: 2rem; max-width: 1260px; }
        .kpi-card {
            background: #ffffff; border: 1px solid #e5e7eb; border-radius: 6px;
            padding: 0.85rem 1rem; margin-bottom: 0.5rem;
        }
        .kpi-label { color: #6b7280; font-size: 0.76rem; text-transform: uppercase; letter-spacing: 0.04em; }
        .kpi-value { color: #111827; font-size: 1.35rem; font-weight: 600; margin-top: 0.15rem; }
        .kpi-sub { color: #4b5563; font-size: 0.80rem; margin-top: 0.15rem; }
        .alert-override {
            background: #fef2f2; border-left: 4px solid #dc2626; border: 1px solid #fecaca;
            border-left-width: 5px; border-radius: 5px; padding: 0.9rem 1rem; color: #991b1b;
            margin: 0.6rem 0 1rem 0;
        }
        .alert-safe {
            background: #ecfdf5; border-left: 4px solid #16a34a; border: 1px solid #bbf7d0;
            border-left-width: 5px; border-radius: 5px; padding: 0.9rem 1rem; color: #166534;
            margin: 0.6rem 0 1rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_predictor() -> MandiPricePredictor:
    return MandiPricePredictor(workspace_root=ROOT)


@st.cache_data
def get_dataset_inventory() -> list[dict[str, Any]]:
    """Read real split counts directly from local datasets/ folder."""
    rows: list[dict[str, Any]] = []
    if not DATASETS_DIR.exists():
        return rows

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
        rows.append(
            {
                "Dataset": f"{base.parent.name}/{base.name}" if base.parent != DATASETS_DIR else base.name,
                "Train": counts["train"],
                "Val": counts["val"],
                "Test": counts["test"],
                "Total": sum(counts.values()),
                "Classes": ", ".join(names),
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
        cls_names = sorted([p.name for p in (cls_dir / "train").iterdir() if p.is_dir()]) if (cls_dir / "train").is_dir() else []
        rows.append(
            {
                "Dataset": "tomato_ripeness/cls_tomato (crops)",
                "Train": c_counts["train"],
                "Val": c_counts["val"],
                "Test": c_counts["test"],
                "Total": sum(c_counts.values()),
                "Classes": ", ".join(cls_names),
            }
        )
    return rows


def _list_sample_images(commodity: str, limit: int = 8) -> list[Path]:
    if commodity == "onion":
        search_dirs = [
            DATASETS_DIR / "onion_grading" / "test" / "images",
            DATASETS_DIR / "onion_grading" / "valid" / "images",
        ]
    else:
        search_dirs = [
            DATASETS_DIR / "tomato_ripeness" / "unified" / "u_defects" / "test" / "images",
            DATASETS_DIR / "tomato_ripeness" / "unified" / "u_extra" / "test" / "images",
            DATASETS_DIR / "tomato_ripeness" / "unified" / "u_conveyor" / "valid" / "images",
        ]
    found: list[Path] = []
    for sdir in search_dirs:
        if sdir.is_dir():
            for p in sorted(sdir.iterdir()):
                if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                    found.append(p)
                    if len(found) >= limit:
                        return found
    return found


def render_kpi(label: str, value: str, sub: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    predictor = get_predictor()

    st.title("Multimodal Onion & Tomato Quality Grading & Mandi Price Platform")
    st.caption(
        "Pre-Trained Instance Segmentation & Ripeness AI + 10-Year Karnataka Mandi Price Forecasting & Spoilage Override"
    )

    with st.sidebar:
        st.header("Platform Controls")
        commodity_label = st.radio("Select Commodity", options=["Onion", "Tomato"], index=0, horizontal=True)
        commodity = commodity_label.lower()
        mandi = st.selectbox("Karnataka Mandi / Benchmark", options=list(SUPPORTED_MANDIS.keys()), index=0)
        use_coin = st.checkbox("Calibrate with Reference Coin (₹5 = 23 mm)", value=False)
        ref_mm = st.number_input("Reference Diameter (mm)", min_value=10.0, max_value=80.0, value=23.0, step=1.0) if use_coin else None
        st.divider()
        st.markdown(
            "**Pre-Trained AI Backends**\n"
            "- **Onion:** Roboflow `onion-grading/7` (Instance Segmentation + AGMARK + HSV)\n"
            "- **Tomato:** Local `YOLO26s` Detector (`640px`) → 10% Padded Crop → `YOLO26s-cls` Ripeness (`160px`)"
        )

    tab1, tab2, tab3 = st.tabs(
        [
            "1. Live Quality Grading & Valuation",
            "2. Karnataka Mandi Price Forecast",
            "3. Dataset & Model Architecture",
        ]
    )

    # =========================================================================
    # TAB 1: LIVE QUALITY GRADING & VALUATION
    # =========================================================================
    with tab1:
        st.subheader(f"Live {commodity_label} Quality Assessment & {mandi} Valuation")
        input_mode = st.radio(
            "Image Input Source",
            options=["Sample from Local Dataset", "Upload Image", "Webcam Capture"],
            horizontal=True,
        )

        image_bgr: np.ndarray | None = None
        if input_mode == "Sample from Local Dataset":
            samples = _list_sample_images(commodity, limit=12)
            if samples:
                chosen = st.selectbox("Choose Sample Test Image", options=samples, format_func=lambda p: p.name)
                image_bgr = cv2.imread(str(chosen))
            else:
                st.warning(f"No sample images found under datasets/ for {commodity}.")
        elif input_mode == "Upload Image":
            uploaded = st.file_uploader(f"Upload {commodity_label} image (JPG/PNG)", type=["jpg", "jpeg", "png", "webp"])
            if uploaded is not None:
                arr = np.frombuffer(uploaded.read(), dtype=np.uint8)
                image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        else:
            cam_img = st.camera_input(f"Capture {commodity_label} batch via webcam")
            if cam_img is not None:
                arr = np.frombuffer(cam_img.getvalue(), dtype=np.uint8)
                image_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)

        if image_bgr is not None:
            with st.spinner(f"Running pre-trained {commodity_label} AI pipeline..."):
                detections, det_meta = detect_and_measure(
                    image_bgr=image_bgr,
                    commodity=commodity,
                    reference_diameter_mm=ref_mm,
                )
                grading = grade_onion_batch(detections) if commodity == "onion" else grade_tomato_batch(detections)
                forecast = predictor.get_forecast(commodity=commodity, mandi=mandi, horizon_days=14)
                rec = compute_batch_recommendation(commodity, grading, forecast)
                annotated_bgr = annotate_detections(image_bgr, grading["items"])

            # Perishability Override Alert Banner
            if rec["override_triggered"]:
                st.markdown(
                    f"""
                    <div class="alert-override">
                        <strong>PERISHABILITY OVERRIDE ACTIVE — {rec['action']}</strong><br/>
                        <span>Reason: {rec['override_reason']}</span><br/>
                        <span>Market Trend ({mandi}, 7-day): {rec['market_trend']} ({rec['expected_7d_change_pct']:+.2f}%),
                        overriding base advice (<em>{rec['base_action']}</em>).</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="alert-safe">
                        <strong>RECOMMENDED ACTION: {rec['action']}</strong><br/>
                        <span>{rec['override_reason']} | {mandi} 7-day outlook: {rec['market_trend']} ({rec['expected_7d_change_pct']:+.2f}%).</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            c1, c2, c3, c4 = st.columns(4)
            with c1:
                render_kpi(
                    "Detected Items",
                    f"{grading['total_items']} {commodity_label}s",
                    f"Backend: {det_meta['backend']}",
                )
            with c2:
                render_kpi(
                    f"Base {mandi} Modal Price",
                    f"₹{rec['base_modal_price_kg']:.2f} / kg",
                    f"7-Day Forecast: ₹{forecast['forecast_7d_price_kg']:.2f}/kg ({rec['expected_7d_change_pct']:+.2f}%)",
                )
            with c3:
                render_kpi(
                    "Quality-Adjusted Price/kg",
                    f"₹{rec['quality_adjusted_price_kg']:.2f} / kg",
                    f"Batch Grade Multiplier: {rec['avg_grade_multiplier']*100:.1f}% (Dominant: {grading['summary_grade']})",
                )
            with c4:
                if commodity == "onion":
                    render_kpi(
                        "Rot / Sprouting Rate",
                        f"{grading['rot_or_sprout_pct']:.1f}%",
                        f"Avg Diameter: {grading['avg_diameter_mm']:.1f} mm (Override >= 5%)",
                    )
                else:
                    render_kpi(
                        "Rotten / Ripe Share",
                        f"{grading['rotten_pct']:.1f}% / {grading['ripe_pct']:.1f}%",
                        f"Avg Diameter: {grading['avg_diameter_mm']:.1f} mm (Override: Rot >3% or Ripe >60%)",
                    )

            img_col1, img_col2 = st.columns(2)
            with img_col1:
                st.image(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB), caption="Original Input Image", use_container_width=True)
            with img_col2:
                st.image(cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB), caption=f"AI Annotated ({det_meta['backend']})", use_container_width=True)

            st.subheader("Per-Item Grade & Measurement Table")
            if grading["items"]:
                if commodity == "onion":
                    tbl_rows = [
                        {
                            "Item #": it["item_id"],
                            "Final Grade": it["grade"],
                            "Roboflow Class": it["model_class"],
                            "Confidence (%)": round(it["model_confidence"] * 100.0, 1),
                            "Diameter (mm)": it["max_diameter"],
                            "HSV Check": it["hsv_note"],
                            "Price Multiplier": f"{it['price_multiplier']*100:.0f}%",
                        }
                        for it in grading["items"]
                    ]
                else:
                    tbl_rows = [
                        {
                            "Item #": it["item_id"],
                            "Final Grade": it["grade"],
                            "Ripeness Class": it["ripeness_class"],
                            "Confidence (%)": round(it["model_confidence"] * 100.0, 1),
                            "Diameter (mm)": it["max_diameter"],
                            "Commercial Tier": it["tier_note"],
                            "Price Multiplier": f"{it['price_multiplier']*100:.0f}%",
                        }
                        for it in grading["items"]
                    ]
                st.dataframe(pd.DataFrame(tbl_rows), use_container_width=True, hide_index=True)
            else:
                st.info("No items detected above confidence threshold. Try another sample or upload a clearer photo.")

    # =========================================================================
    # TAB 2: KARNATAKA MANDI PRICE FORECAST
    # =========================================================================
    with tab2:
        st.subheader(f"{mandi} {commodity_label} Wholesale Price Forecast (30-Day History + 14-Day Outlook)")
        f_data = predictor.get_forecast(commodity=commodity, mandi=mandi, horizon_days=14, history_days=30)

        fc1, fc2, fc3, fc4 = st.columns(4)
        with fc1:
            render_kpi("Latest Modal Price", f"₹{f_data['current_modal_price_kg']:.2f} / kg", f"As of {f_data['last_observed_date']}")
        with fc2:
            render_kpi("7-Day Forecast", f"₹{f_data['forecast_7d_price_kg']:.2f} / kg", f"Change: {f_data['expected_7d_change_pct']:+.2f}%")
        with fc3:
            render_kpi("14-Day Forecast", f"₹{f_data['forecast_14d_price_kg']:.2f} / kg", f"Mandi: {mandi}")
        with fc4:
            render_kpi("Market Regime", f_data["market_trend"], "Ridge + 2016–2025 Seasonal Anchor")

        hist_df = pd.DataFrame(f_data["history"])
        fc_df = pd.DataFrame(f_data["forecast"])

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist_df["date"],
                y=hist_df["price_kg"],
                mode="lines+markers",
                name="30-Day Observed Price (₹/kg)",
                line={"color": "#335c67", "width": 2.2},
                marker={"size": 4},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=fc_df["date"],
                y=fc_df["price_kg"],
                mode="lines+markers",
                name="14-Day Forecast (₹/kg)",
                line={"color": "#9a3412", "width": 2.4, "dash": "dash"},
                marker={"size": 5},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fc_df["date"], fc_df["date"][::-1]]),
                y=pd.concat([fc_df["upper_kg"], fc_df["lower_kg"][::-1]]),
                fill="toself",
                fillcolor="rgba(154, 52, 18, 0.12)",
                line={"color": "rgba(255,255,255,0)"},
                name="80% Confidence Band",
            )
        )
        fig.update_layout(
            template="plotly_white",
            height=420,
            yaxis_title="Wholesale Modal Price (₹ / kg)",
            xaxis_title="Date",
            legend={"orientation": "h", "yanchor": "top", "y": -0.20, "xanchor": "center", "x": 0.5},
            margin={"l": 50, "r": 25, "t": 35, "b": 95},
            hovermode="x unified",
        )
        st.plotly_chart(fig, use_container_width=True)

        if f_data["expected_7d_change_pct"] >= 3.0:
            st.success(
                f"**Cold-Storage Market Signal ({mandi}):** 7-day forecast is **Bullish ({f_data['expected_7d_change_pct']:+.2f}%)**. "
                "Healthy batches (Onion rot/sprouting < 5%; Tomato rotten <= 3% and ripe <= 60%) qualify for **HOLD IN COLD STORAGE**."
            )
        elif f_data["expected_7d_change_pct"] <= -3.0:
            st.warning(
                f"**Cold-Storage Market Signal ({mandi}):** 7-day forecast is **Bearish ({f_data['expected_7d_change_pct']:+.2f}%)**. "
                "Recommended to **SELL NOW** to avoid downward price pressure."
            )
        else:
            st.info(
                f"**Cold-Storage Market Signal ({mandi}):** 7-day forecast is **Stable ({f_data['expected_7d_change_pct']:+.2f}%)**. "
                "Dispatch steadily based on batch freshness and transport availability."
            )

    # =========================================================================
    # TAB 3: DATASET & MODEL ARCHITECTURE
    # =========================================================================
    with tab3:
        st.subheader("Verified Local CV Datasets (Disk Inventory)")
        inv_rows = get_dataset_inventory()
        if inv_rows:
            st.dataframe(pd.DataFrame(inv_rows), use_container_width=True, hide_index=True)

        st.subheader("Sample Images from Local Datasets")
        sc1, sc2 = st.columns(2)
        with sc1:
            st.markdown("**Onion Grading (`datasets/onion_grading/`)**")
            o_samples = _list_sample_images("onion", limit=3)
            if o_samples:
                cols = st.columns(len(o_samples))
                for col, p in zip(cols, o_samples):
                    col.image(str(p), caption=p.name[:24], use_container_width=True)
        with sc2:
            st.markdown("**Tomato Ripeness & Rot (`datasets/tomato_ripeness/`)**")
            t_samples = _list_sample_images("tomato", limit=3)
            if t_samples:
                cols = st.columns(len(t_samples))
                for col, p in zip(cols, t_samples):
                    col.image(str(p), caption=p.name[:24], use_container_width=True)

        st.subheader("Transfer-Learning Architecture & Grading Rules")
        ac1, ac2 = st.columns(2)
        with ac1:
            st.markdown("**AGMARK Onion Grading Rules (Conservative Worst-Grade Rule)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Grade": "Grade A", "Roboflow Class": "Extra Class", "Diameter": ">= 55 mm", "Price Multiplier": "100%"},
                        {"Grade": "Grade B", "Roboflow Class": "Class 1", "Diameter": "40–55 mm", "Price Multiplier": "80%"},
                        {"Grade": "Grade C", "Roboflow Class": "Class 2", "Diameter": "30–40 mm", "Price Multiplier": "55%"},
                        {"Grade": "Grade D (Reject)", "Roboflow Class": "Reject / HSV Rot", "Diameter": "< 30 mm", "Price Multiplier": "0%"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )
        with ac2:
            st.markdown("**Commercial Tomato Ripeness & Size Rules (2-Stage YOLO26s)**")
            st.dataframe(
                pd.DataFrame(
                    [
                        {"Grade": "Grade A", "Ripeness Class": "ripe / half_ripe", "Diameter": ">= 50 mm", "Price Multiplier": "100%"},
                        {"Grade": "Grade B", "Ripeness Class": "ripe / half_ripe / unripe", "Diameter": "35–50 mm (or mature unripe)", "Price Multiplier": "70%"},
                        {"Grade": "Grade C", "Ripeness Class": "Any non-rotten", "Diameter": "< 35 mm", "Price Multiplier": "45%"},
                        {"Grade": "Grade D (Reject)", "Ripeness Class": "rotten", "Diameter": "Any", "Price Multiplier": "0% (Processing)"},
                    ]
                ),
                use_container_width=True,
                hide_index=True,
            )


if __name__ == "__main__":
    main()
