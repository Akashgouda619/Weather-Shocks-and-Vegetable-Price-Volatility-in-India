"""Academic dashboard for Karnataka Vegetable Price Volatility (FY 2024-25)."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_CPI_DIR = ROOT / "data" / "raw" / "cpi"
OUTPUTS_DIR = ROOT / "outputs"
JUNIT_PATH = OUTPUTS_DIR / "pytest_junit.xml"

COLOR_TOMATO = "#9a3412"
COLOR_ONION = "#335c67"
COLOR_GREEN = "#2d6a4f"
COLOR_SLATE = "#475569"
COLOR_AMBER = "#b45309"


st.set_page_config(
    page_title="Weather Shocks & Vegetable Price Volatility — Karnataka FY 2024-25",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background-color: #f8f9fa;
        color: #1f2937;
      }
      .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
      }
      .academic-note {
        background-color: #ffffff;
        border: 1px solid #d1d5db;
        border-left: 4px solid #2d6a4f;
        padding: 0.85rem 1.05rem;
        margin: 0.75rem 0 1.25rem 0;
        border-radius: 4px;
        font-size: 0.92rem;
        line-height: 1.5;
        color: #1f2937;
      }
      .kpi-card {
        background-color: #ffffff;
        border: 1px solid #d1d5db;
        padding: 0.85rem 1rem;
        border-radius: 4px;
        min-height: 96px;
      }
      .kpi-label {
        font-size: 0.8rem;
        color: #4b5563;
        margin-bottom: 0.25rem;
      }
      .kpi-val {
        font-size: 1.22rem;
        font-weight: 600;
        color: #1f2937;
        line-height: 1.3;
      }
      .kpi-sub {
        font-size: 0.78rem;
        color: #4b5563;
        margin-top: 0.25rem;
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_all_data() -> dict[str, object]:
    daily = pd.read_csv(PROCESSED_DIR / "master_daily_ka_2024_25.csv")
    monthly = pd.read_csv(PROCESSED_DIR / "master_monthly_ka_2024_25.csv")
    eda = pd.read_csv(OUTPUTS_DIR / "eda_commodity_comparison.csv")
    reg = pd.read_csv(OUTPUTS_DIR / "regression_results.csv")
    metrics = pd.read_csv(OUTPUTS_DIR / "forecast_metrics.csv")
    preds = pd.read_csv(OUTPUTS_DIR / "forecast_predictions.csv")
    cpi_items = pd.read_csv(RAW_CPI_DIR / "cpi_tomato_onion_item_2024_25.csv")
    summary = json.loads((OUTPUTS_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    return {
        "daily": daily,
        "monthly": monthly,
        "eda": eda,
        "reg": reg,
        "metrics": metrics,
        "preds": preds,
        "cpi_items": cpi_items,
        "summary": summary,
    }


def _apply_clean_plotly_layout(
    fig: go.Figure,
    height: int = 460,
    legend_y: float = -0.22,
    top_margin: int = 24,
    bottom_margin: int = 105,
) -> go.Figure:
    fig.update_layout(
        plot_bgcolor="#ffffff",
        paper_bgcolor="#ffffff",
        font=dict(color="#1f2937", size=12),
        height=height,
        margin=dict(l=60, r=30, t=top_margin, b=bottom_margin),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=legend_y,
            xanchor="left",
            x=0,
            bgcolor="#ffffff",
            bordercolor="#d1d5db",
            borderwidth=1,
            font=dict(size=11),
        ),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#e5e7eb", linecolor="#cbd5e1", automargin=True)
    fig.update_yaxes(showgrid=True, gridcolor="#e5e7eb", linecolor="#cbd5e1", automargin=True)
    return fig


def _parse_junit_xml(xml_path: Path) -> tuple[dict[str, int], pd.DataFrame]:
    if not xml_path.exists():
        return {}, pd.DataFrame()
    tree = ET.parse(xml_path)
    root = tree.getroot()
    suite = root.find("testsuite") if root.tag != "testsuite" else root
    if suite is None:
        return {}, pd.DataFrame()

    counts = {
        "tests": int(suite.attrib.get("tests", 0)),
        "failures": int(suite.attrib.get("failures", 0)),
        "errors": int(suite.attrib.get("errors", 0)),
        "skipped": int(suite.attrib.get("skipped", 0)),
    }
    rows = []
    for tc in suite.findall("testcase"):
        status = "PASS"
        detail = ""
        if tc.find("failure") is not None:
            status = "FAIL"
            detail = tc.find("failure").attrib.get("message", "")
        elif tc.find("error") is not None:
            status = "ERROR"
            detail = tc.find("error").attrib.get("message", "")
        elif tc.find("skipped") is not None:
            status = "SKIPPED"
        rows.append(
            {
                "Checkpoint Test": tc.attrib.get("name", ""),
                "Status": status,
                "Duration (s)": round(float(tc.attrib.get("time", 0.0)), 3),
                "Detail": detail,
            }
        )
    return counts, pd.DataFrame(rows)


def main() -> None:
    st.title("Weather Shocks and Vegetable Price Volatility in Karnataka (FY 2024-25)")
    st.caption(
        "RVCE V Semester PoME Project | April 2024 - March 2025 | "
        "Sources: CEDA Agmarknet, Open-Meteo Archive, MoSPI CPI (Base 2012=100)"
    )

    data = load_all_data()
    daily: pd.DataFrame = data["daily"]  # type: ignore[assignment]
    monthly: pd.DataFrame = data["monthly"]  # type: ignore[assignment]
    eda: pd.DataFrame = data["eda"]  # type: ignore[assignment]
    reg: pd.DataFrame = data["reg"]  # type: ignore[assignment]
    metrics: pd.DataFrame = data["metrics"]  # type: ignore[assignment]
    preds: pd.DataFrame = data["preds"]  # type: ignore[assignment]
    cpi_items: pd.DataFrame = data["cpi_items"]  # type: ignore[assignment]
    summary: dict = data["summary"]  # type: ignore[assignment]

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "1. Overview & Volatility",
            "2. Weather Anomalies & Arrivals",
            "3. CPI (Tomato & Onion)",
            "4. Forecast Check (Model A vs. B)",
            "5. Checkpoint Tests",
        ]
    )

    # --- TAB 1: Overview & Volatility ---
    with tab1:
        st.subheader("Perishable Tomato vs. Semi-Storable Onion (Karnataka Wholesale)")
        tom_row = eda[eda["commodity"] == "Tomato"].iloc[0]
        oni_row = eda[eda["commodity"] == "Onion"].iloc[0]

        c1, c2, c3, c4 = st.columns(4, gap="medium")
        c1.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Tomato Mean Modal Price</div>"
            f"<div class='kpi-val'>INR {tom_row['modal_price_mean']:,.1f} / qtl</div>"
            f"<div class='kpi-sub'>Range: INR {tom_row['modal_price_min']:,.0f} – {tom_row['modal_price_max']:,.0f}</div></div>",
            unsafe_allow_html=True,
        )
        c2.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Tomato Full-Year CV</div>"
            f"<div class='kpi-val'>{tom_row['modal_price_cv_pct']:.2f}%</div>"
            f"<div class='kpi-sub'>30d rolling CV mean: {tom_row['volatility_30d_cv_mean_pct']:.2f}%</div></div>",
            unsafe_allow_html=True,
        )
        c3.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Onion Mean Modal Price</div>"
            f"<div class='kpi-val'>INR {oni_row['modal_price_mean']:,.1f} / qtl</div>"
            f"<div class='kpi-sub'>Range: INR {oni_row['modal_price_min']:,.0f} – {oni_row['modal_price_max']:,.0f}</div></div>",
            unsafe_allow_html=True,
        )
        c4.markdown(
            f"<div class='kpi-card'><div class='kpi-label'>Onion Full-Year CV</div>"
            f"<div class='kpi-val'>{oni_row['modal_price_cv_pct']:.2f}%</div>"
            f"<div class='kpi-sub'>30d rolling CV mean: {oni_row['volatility_30d_cv_mean_pct']:.2f}%</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("")
        st.markdown("#### Tomato vs. Onion: Daily Modal Price and 30-Day Rolling Volatility")
        tom_d = daily[(daily["commodity"] == "Tomato") & (daily["modal_price"].notna())]
        oni_d = daily[(daily["commodity"] == "Onion") & (daily["modal_price"].notna())]

        fig1 = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.15,
            subplot_titles=(
                "Daily Wholesale Modal Price (INR/Quintal)",
                "30-Day Rolling Coefficient of Variation (%)",
            ),
        )
        fig1.add_trace(
            go.Scatter(x=tom_d["date"], y=tom_d["modal_price"], name="Tomato Modal Price", line=dict(color=COLOR_TOMATO, width=1.8)),
            row=1, col=1,
        )
        fig1.add_trace(
            go.Scatter(x=oni_d["date"], y=oni_d["modal_price"], name="Onion Modal Price", line=dict(color=COLOR_ONION, width=1.8)),
            row=1, col=1,
        )
        fig1.add_trace(
            go.Scatter(x=tom_d["date"], y=tom_d["volatility_30d_cv"], name="Tomato 30d CV (%)", line=dict(color=COLOR_TOMATO, width=1.6, dash="dot")),
            row=2, col=1,
        )
        fig1.add_trace(
            go.Scatter(x=oni_d["date"], y=oni_d["volatility_30d_cv"], name="Onion 30d CV (%)", line=dict(color=COLOR_ONION, width=1.6, dash="dot")),
            row=2, col=1,
        )
        fig1.update_yaxes(title_text="INR / Quintal", row=1, col=1)
        fig1.update_yaxes(title_text="CV (%)", row=2, col=1)
        _apply_clean_plotly_layout(fig1, height=580, legend_y=-0.14, top_margin=44, bottom_margin=105)
        st.plotly_chart(fig1, width="stretch")

        st.markdown("#### Comparative Summary Table")
        st.dataframe(eda, width="stretch", hide_index=True)

    # --- TAB 2: Weather Anomalies & Arrivals ---
    with tab2:
        st.subheader("Daily Weather Anomalies, Wholesale Arrivals, and OLS/HAC Associations")
        st.markdown(
            "<div class='academic-note'>"
            "<strong>Baseline &amp; Data Integrity Notes:</strong> "
            "Weather anomalies use a strictly backward-looking trailing 30-day baseline: "
            "<code>anomaly[t] = value[t] - mean(value[t-30 : t-1])</code> (zero future leakage). "
            "CEDA Agmarknet reported zero state-level arrival rows for June-July 2024; those 61 days are preserved as "
            "<code>NaN</code> and never imputed. Regressions below report observational OLS/HAC (Newey-West, maxlags=7) "
            "associations only — not causal proof."
            "</div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Karnataka Daily Weather Shocks and Wholesale Arrivals (FY 2024-25)")
        w_df = daily[daily["commodity"] == "Tomato"].copy()
        fig2 = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.16,
            specs=[[{"secondary_y": True}], [{"secondary_y": False}]],
            subplot_titles=(
                "Karnataka State-Averaged Rainfall (mm) & Tmax Anomaly (°C)",
                "Daily Wholesale Arrivals (Tonnes; Jun-Jul 2024 Unavailable in Source)",
            ),
        )
        fig2.add_trace(
            go.Bar(x=w_df["date"], y=w_df["rainfall_mm"], name="Rainfall (mm)", marker_color="#93c5fd"),
            row=1, col=1, secondary_y=False,
        )
        fig2.add_trace(
            go.Scatter(x=w_df["date"], y=w_df["temp_max_anomaly_c"], name="Tmax Anomaly (°C)", line=dict(color=COLOR_AMBER, width=1.5)),
            row=1, col=1, secondary_y=True,
        )
        tom_q = daily[(daily["commodity"] == "Tomato") & (daily["quantity"].notna())]
        oni_q = daily[(daily["commodity"] == "Onion") & (daily["quantity"].notna())]
        fig2.add_trace(
            go.Scatter(x=tom_q["date"], y=tom_q["quantity"], name="Tomato Arrivals (t)", line=dict(color=COLOR_TOMATO, width=1.5)),
            row=2, col=1,
        )
        fig2.add_trace(
            go.Scatter(x=oni_q["date"], y=oni_q["quantity"], name="Onion Arrivals (t)", line=dict(color=COLOR_ONION, width=1.5)),
            row=2, col=1,
        )
        fig2.add_vrect(
            x0="2024-06-01",
            x1="2024-07-31",
            fillcolor="#e5e7eb",
            opacity=0.65,
            line_width=0,
            annotation_text="Jun-Jul 2024: No CEDA arrival rows",
            annotation_position="top",
            annotation_font_size=11,
            annotation_yshift=-8,
            row=2,
            col=1,
        )
        fig2.update_yaxes(title_text="Rainfall (mm)", row=1, col=1, secondary_y=False)
        fig2.update_yaxes(title_text="Tmax Anomaly (°C)", row=1, col=1, secondary_y=True)
        fig2.update_yaxes(title_text="Quantity (Tonnes)", row=2, col=1)
        _apply_clean_plotly_layout(fig2, height=580, legend_y=-0.14, top_margin=44, bottom_margin=105)
        st.plotly_chart(fig2, width="stretch")

        st.markdown("#### OLS / Newey-West HAC Regression Results")
        col_reg1, col_reg2 = st.columns(2, gap="medium")
        with col_reg1:
            sel_comm = st.selectbox("Select Commodity for OLS/HAC Coefficients", ["Tomato", "Onion"], key="reg_comm")
        with col_reg2:
            sel_spec = st.selectbox(
                "Select Specification",
                sorted(reg["spec"].unique().tolist()),
                key="reg_spec",
            )
        st.markdown("")
        reg_view = reg[(reg["commodity"] == sel_comm) & (reg["spec"] == sel_spec)][
            ["term", "coef", "hac_se", "t_stat", "p_value", "ci_low", "ci_high", "n_obs", "r_squared"]
        ]
        st.dataframe(reg_view, width="stretch", hide_index=True)

    # --- TAB 3: CPI (Tomato & Onion) ---
    with tab3:
        st.subheader("Monthly Consumer Price Index for Tomato & Onion (Base 2012=100) vs. Wholesale Prices")
        st.markdown(
            "<div class='academic-note'>"
            "<strong>Measurement &amp; Scope Note:</strong> MoSPI publishes official item-level CPI "
            "(Base <code>2012=100</code>) for <strong>Tomato</strong> and <strong>Onion</strong> at the All-India Combined level "
            "(item-level indices are not published at the state level). Wholesale mandi modal prices "
            "(INR/quintal in Karnataka) and retail CPI (<code>2012=100</code>) sit on separate scales."
            "</div>",
            unsafe_allow_html=True,
        )

        metric_view = st.radio(
            "Metric View",
            ["CPI Index (Base 2012=100)", "YoY Inflation (%)"],
            horizontal=True,
        )
        cpi_df = cpi_items.sort_values("year_month")

        st.markdown(f"#### Tomato & Onion Monthly {metric_view}")
        fig3 = go.Figure()
        if metric_view == "CPI Index (Base 2012=100)":
            tom_col, oni_col = "tomato_cpi_index", "onion_cpi_index"
            y_title = "CPI Index (Base 2012=100)"
        else:
            tom_col, oni_col = "tomato_cpi_yoy_pct", "onion_cpi_yoy_pct"
            y_title = "YoY Inflation (%)"

        fig3.add_trace(
            go.Scatter(x=cpi_df["year_month"], y=cpi_df[tom_col], name="Tomato CPI", line=dict(color=COLOR_TOMATO, width=2.2))
        )
        fig3.add_trace(
            go.Scatter(x=cpi_df["year_month"], y=cpi_df[oni_col], name="Onion CPI", line=dict(color=COLOR_ONION, width=2.2))
        )
        fig3.update_yaxes(title_text=y_title)
        _apply_clean_plotly_layout(fig3, height=460, legend_y=-0.22, top_margin=24, bottom_margin=105)
        st.plotly_chart(fig3, width="stretch")

        st.markdown("#### Monthly Tomato & Onion CPI (Base 2012=100) vs. Karnataka Wholesale Prices")
        cpi_cols = [
            "year_month",
            "tomato_cpi_index",
            "tomato_cpi_yoy_pct",
            "tomato_cpi_mom_pct",
            "onion_cpi_index",
            "onion_cpi_yoy_pct",
            "onion_cpi_mom_pct",
        ]
        m_tom = monthly[monthly["commodity"] == "Tomato"][["year_month", "modal_price_mean"]].rename(
            columns={"modal_price_mean": "tomato_wholesale_mean_inr"}
        )
        m_oni = monthly[monthly["commodity"] == "Onion"][["year_month", "modal_price_mean"]].rename(
            columns={"modal_price_mean": "onion_wholesale_mean_inr"}
        )
        cpi_table = cpi_df[cpi_cols].merge(m_tom, on="year_month").merge(m_oni, on="year_month")
        st.dataframe(cpi_table, width="stretch", hide_index=True)

    # --- TAB 4: Forecast Check (Model A vs. B) ---
    with tab4:
        st.subheader("Chronological Out-of-Sample Forecast Evaluation (Jan - Mar 2025)")
        st.markdown(
            f"<div class='academic-note'>"
            f"<strong>Strict Chronological Split (Zero Shuffling):</strong> Training window <code>2024-04 .. {summary['train_end_date']}</code>; "
            f"Holdout test window <code>{summary['test_start_date']} .. 2025-03-31</code>. "
            f"All predictors use lagged values (&le; t-1). Model B adds lagged rainfall &amp; temperature anomalies to Model A."
            f"</div>",
            unsafe_allow_html=True,
        )

        st.markdown("#### Test-Set Accuracy Metrics (MAE, RMSE in INR/qtl; MAPE in %)")
        st.dataframe(metrics, width="stretch", hide_index=True)

        st.markdown("")
        delta_rows = []
        for comm, models_dict in summary["weather_delta_B_minus_A"].items():
            for mname, dvals in models_dict.items():
                delta_rows.append(
                    {
                        "Commodity": comm,
                        "Model": mname,
                        "MAE Delta (B - A)": dvals["mae_delta_B_minus_A"],
                        "RMSE Delta (B - A)": dvals["rmse_delta_B_minus_A"],
                        "Weather Improved MAE?": "Yes" if dvals["weather_improved_mae"] else "No",
                        "Weather Improved RMSE?": "Yes" if dvals["weather_improved_rmse"] else "No",
                    }
                )
        st.markdown("#### Honest Weather Marginal Impact (Negative Delta = Model B Reduced Error)")
        st.dataframe(pd.DataFrame(delta_rows), width="stretch", hide_index=True)

        st.markdown("")
        f_comm = st.selectbox("Select Commodity to Inspect Predictions", ["Tomato", "Onion"], key="fc_comm")
        st.markdown(f"#### {f_comm}: Test Period Actual vs. Model A & Model B (Jan–Mar 2025)")
        p_sub = preds[preds["commodity"] == f_comm]
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter(x=p_sub["date"], y=p_sub["actual_modal_price"], name="Actual Modal Price", line=dict(color="#111827", width=2.2)))
        fig4.add_trace(go.Scatter(x=p_sub["date"], y=p_sub["naive_pred"], name="Naive (Last Observed)", line=dict(color=COLOR_SLATE, width=1.4, dash="dot")))
        fig4.add_trace(go.Scatter(x=p_sub["date"], y=p_sub["ridge_regression_model_a"], name="Ridge (Model A)", line=dict(color=COLOR_GREEN, width=1.6, dash="dash")))
        fig4.add_trace(go.Scatter(x=p_sub["date"], y=p_sub["ridge_regression_model_b"], name="Ridge (Model B + Weather)", line=dict(color=COLOR_ONION, width=1.6)))
        fig4.add_trace(go.Scatter(x=p_sub["date"], y=p_sub["xgboost_model_b"], name="XGBoost (Model B + Weather)", line=dict(color=COLOR_TOMATO, width=1.5)))
        fig4.update_yaxes(title_text="INR / Quintal")
        _apply_clean_plotly_layout(fig4, height=460, legend_y=-0.22, top_margin=24, bottom_margin=105)
        st.plotly_chart(fig4, width="stretch")

    # --- TAB 5: Checkpoint Tests ---
    with tab5:
        st.subheader("Automated Pipeline Verification Checkpoints (pytest)")
        st.markdown("")
        if st.button("Re-run Checkpoint Tests"):
            res = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    "-v",
                    str(ROOT / "tests" / "test_pipeline.py"),
                    f"--junitxml={JUNIT_PATH}",
                ],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
            st.code(res.stdout + ("\n" + res.stderr if res.stderr else ""))

        st.markdown("")
        counts, test_df = _parse_junit_xml(JUNIT_PATH)
        if counts:
            passed = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
            st.write(
                f"**Recorded Run Summary:** {passed}/{counts['tests']} passed | "
                f"Failures: {counts['failures']} | Errors: {counts['errors']}"
            )
            st.dataframe(test_df, width="stretch", hide_index=True)
        else:
            st.info("No junit XML report found yet. Run pytest to generate outputs/pytest_junit.xml.")


if __name__ == "__main__":
    main()
