"""Academic dashboard for Karnataka Vegetable Price Volatility (2016-2025 Weekly Panel)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = ROOT / "data" / "processed"
RAW_MULTIYEAR_DIR = ROOT / "data" / "raw" / "multiyear"
OUTPUTS_DIR = ROOT / "outputs"

COLORS = {
    "Tomato": "#9a3412",
    "Onion": "#335c67",
    "Rain": "#2d6a4f",
    "Heat": "#b45309",
    "Neutral": "#475569",
    "Muted": "#94a3b8",
}

st.set_page_config(
    page_title="Weather Shocks & Vegetable Price Volatility — Karnataka (2016-2025)",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background-color: #f8f9fa;
            color: #1f2937;
        }
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
            max-width: 1240px;
        }
        h1, h2, h3 {
            color: #111827;
            font-weight: 600;
            letter-spacing: -0.01em;
        }
        .subtitle {
            color: #4b5563;
            font-size: 0.96rem;
            margin-top: -0.35rem;
            margin-bottom: 0.9rem;
        }
        .kpi-card {
            background: #ffffff;
            border: 1px solid #e5e7eb;
            border-radius: 6px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.5rem;
        }
        .kpi-label {
            color: #6b7280;
            font-size: 0.77rem;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .kpi-value {
            color: #111827;
            font-size: 1.32rem;
            font-weight: 600;
        }
        .kpi-note {
            color: #4b5563;
            font-size: 0.80rem;
            margin-top: 0.2rem;
        }
        .note-box {
            background: #ffffff;
            border-left: 3px solid #2d6a4f;
            border-top: 1px solid #e5e7eb;
            border-right: 1px solid #e5e7eb;
            border-bottom: 1px solid #e5e7eb;
            border-radius: 4px;
            padding: 0.75rem 1rem;
            font-size: 0.90rem;
            color: #374151;
            margin: 0.6rem 0 1rem 0;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_all_data() -> dict[str, object]:
    weekly = pd.read_csv(PROCESSED_DIR / "master_weekly_ka_2016_2025.csv")
    monthly = pd.read_csv(PROCESSED_DIR / "master_monthly_ka_2016_2025.csv")
    eda = pd.read_csv(OUTPUTS_DIR / "eda_commodity_comparison.csv")
    spearman = pd.read_csv(OUTPUTS_DIR / "weather_lag_correlations.csv")
    shock_cmp = pd.read_csv(OUTPUTS_DIR / "shock_vs_normal_comparison.csv")
    metrics = pd.read_csv(OUTPUTS_DIR / "forecast_metrics.csv")
    preds = pd.read_csv(OUTPUTS_DIR / "forecast_predictions.csv")
    feat_imp = pd.read_csv(OUTPUTS_DIR / "feature_importance.csv")
    cpi_items = pd.read_csv(RAW_MULTIYEAR_DIR / "cpi_tomato_onion_item_2016_2025.csv")
    summary = json.loads((OUTPUTS_DIR / "analysis_summary.json").read_text(encoding="utf-8"))
    return {
        "weekly": weekly,
        "monthly": monthly,
        "eda": eda,
        "spearman": spearman,
        "shock_cmp": shock_cmp,
        "metrics": metrics,
        "preds": preds,
        "feat_imp": feat_imp,
        "cpi_items": cpi_items,
        "summary": summary,
    }


def _apply_academic_layout(fig: go.Figure, height: int = 380, bottom_margin: int = 105) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        paper_bgcolor="#ffffff",
        plot_bgcolor="#ffffff",
        font={"color": "#1f2937", "size": 12},
        margin={"l": 50, "r": 25, "t": 42, "b": bottom_margin},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.22,
            "xanchor": "center",
            "x": 0.5,
        },
        hovermode="x unified",
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f1f5f9", linecolor="#d1d5db")
    fig.update_yaxes(showgrid=True, gridcolor="#f1f5f9", linecolor="#d1d5db")
    return fig


def render_kpi_card(label: str, value: str, note: str) -> None:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    data = load_all_data()
    weekly_df: pd.DataFrame = data["weekly"]  # type: ignore[assignment]
    monthly_df: pd.DataFrame = data["monthly"]  # type: ignore[assignment]
    eda_df: pd.DataFrame = data["eda"]  # type: ignore[assignment]
    spearman_df: pd.DataFrame = data["spearman"]  # type: ignore[assignment]
    shock_df: pd.DataFrame = data["shock_cmp"]  # type: ignore[assignment]
    metrics_df: pd.DataFrame = data["metrics"]  # type: ignore[assignment]
    preds_df: pd.DataFrame = data["preds"]  # type: ignore[assignment]
    imp_df: pd.DataFrame = data["feat_imp"]  # type: ignore[assignment]
    cpi_items_df: pd.DataFrame = data["cpi_items"]  # type: ignore[assignment]
    summary: dict = data["summary"]  # type: ignore[assignment]

    st.title("Weather Shocks and Vegetable Price Volatility in India")
    st.markdown(
        "<div class='subtitle'>Karnataka Case Study: Tomato vs. Onion (2016–2025 Weekly Panel · "
        "Train 2016–2024, Test Jan–Oct 2025) · Sources: CEDA Agmarknet, Open-Meteo, MoSPI CPI</div>",
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Study Scope & Filters")
        comm_choice = st.radio(
            "Commodity View",
            options=["Both (Compare)", "Tomato", "Onion"],
            index=0,
        )
        min_yr = int(weekly_df["year"].min())
        max_yr = int(weekly_df["year"].max())
        yr_range = st.slider(
            "Chart Year Window",
            min_value=min_yr,
            max_value=max_yr,
            value=(min_yr, max_yr),
        )
        st.divider()
        st.subheader("Methodology at a Glance")
        st.markdown(
            "- **Weekly Aggregation (W-SUN):** Smooths daily mandi noise so week-to-week weather effects are measurable.\n"
            "- **Spearman + Shock vs. Normal:** Assumption-light tests across 0–8 week crop lags.\n"
            "- **Zero-Leakage ML:** Weather baselines, seasonal averages, and ML models fit on **2016–2024** only; tested on **2025**."
        )
        st.divider()
        st.subheader("10-Year Summary (2016–2025)")
        st.dataframe(
            eda_df[["commodity", "mean_modal_price", "overall_cv_pct", "observed_price_weeks"]],
            use_container_width=True,
            hide_index=True,
        )

    selected_comms = ["Tomato", "Onion"] if comm_choice.startswith("Both") else [comm_choice]
    w_filt = weekly_df[
        weekly_df["commodity"].isin(selected_comms)
        & (weekly_df["year"] >= yr_range[0])
        & (weekly_df["year"] <= yr_range[1])
    ].copy()
    m_filt = monthly_df[
        monthly_df["commodity"].isin(selected_comms)
        & (monthly_df["year_month"].str.slice(0, 4).astype(int) >= yr_range[0])
        & (monthly_df["year_month"].str.slice(0, 4).astype(int) <= yr_range[1])
    ].copy()

    t_eda = eda_df[eda_df["commodity"] == "Tomato"].iloc[0]
    o_eda = eda_df[eda_df["commodity"] == "Onion"].iloc[0]
    best_t = summary["best_models_2025"]["Tomato"]
    best_o = summary["best_models_2025"]["Onion"]

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_kpi_card(
            "Tomato Volatility (2016–2025)",
            f"{t_eda['overall_cv_pct']:.1f}% CV",
            f"Mean Rs {t_eda['mean_modal_price']:,.0f}/qtl · {int(t_eda['observed_price_weeks'])} weeks",
        )
    with c2:
        render_kpi_card(
            "Onion Volatility (2016–2025)",
            f"{o_eda['overall_cv_pct']:.1f}% CV",
            f"Mean Rs {o_eda['mean_modal_price']:,.0f}/qtl · {int(o_eda['observed_price_weeks'])} weeks",
        )
    with c3:
        heat_4w = shock_df[
            (shock_df["commodity"] == "Tomato")
            & (shock_df["shock_definition"].str.startswith("Heat Stress"))
            & (shock_df["outcome_metric"] == "Price +4 Weeks (Rs/qtl)")
        ].iloc[0]
        render_kpi_card(
            "Tomato Heat Shock (+4 Weeks)",
            f"+{heat_4w['pct_diff_vs_normal']:.1f}%",
            f"Rs {heat_4w['shock_mean']:,.0f} vs Rs {heat_4w['normal_mean']:,.0f} (p={heat_4w['mannwhitney_p']:.4f})",
        )
    with c4:
        render_kpi_card(
            "2025 ML Forecast vs. Naive",
            "Both Beat Naive",
            f"Tomato Ridge: -{abs(((best_t['best_rmse'] - best_t['naive_rmse']) / best_t['naive_rmse']) * 100):.1f}% RMSE · Onion RF (+W): {best_o['best_mape_pct']:.2f}% MAPE",
        )

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Overview & Volatility",
            "2. Weather Shocks & Lag Analysis",
            "3. CPI (Tomato & Onion)",
            "4. Forecast Check (2025 Model A vs. B)",
        ]
    )

    with tab1:
        st.subheader("Weekly Wholesale Prices & 4-Week Rolling Volatility (2016–2025)")
        st.markdown(
            "<div class='note-box'>"
            "<strong>Honest Data Policy:</strong> Missing CEDA arrival weeks (such as June–July 2024) are left blank "
            "and CEDA data stops at <strong>October 30, 2025</strong> (never fabricated for Nov–Dec 2025). "
            "Training covers 2016–2024 (470 weeks); out-of-sample testing covers Jan–Oct 2025 (44 weeks)."
            "</div>",
            unsafe_allow_html=True,
        )

        fig_p = go.Figure()
        for comm in selected_comms:
            sub = w_filt[w_filt["commodity"] == comm]
            fig_p.add_trace(
                go.Scatter(
                    x=sub["week_end"],
                    y=sub["modal_price_mean"],
                    mode="lines",
                    name=f"{comm} Modal Price (Rs/qtl)",
                    line={"color": COLORS[comm], "width": 1.8},
                )
            )
        fig_p.add_vline(x="2025-01-01", line_dash="dash", line_color=COLORS["Neutral"])
        fig_p.update_layout(title="Weekly Average Wholesale Modal Price (Dashed Line = 2025 Test Start)", yaxis_title="Rs / Quintal")
        _apply_academic_layout(fig_p, height=370)
        st.plotly_chart(fig_p, use_container_width=True)

        col_a, col_b = st.columns(2)
        with col_a:
            fig_v = go.Figure()
            for comm in selected_comms:
                sub = w_filt[w_filt["commodity"] == comm]
                fig_v.add_trace(
                    go.Scatter(
                        x=sub["week_end"],
                        y=sub["volatility_4w_cv"],
                        mode="lines",
                        name=f"{comm} 4-Week CV (%)",
                        line={"color": COLORS[comm], "width": 1.6},
                    )
                )
            fig_v.add_vline(x="2025-01-01", line_dash="dash", line_color=COLORS["Neutral"])
            fig_v.update_layout(title="4-Week Rolling Price Volatility (CV %)", yaxis_title="CV (%)")
            _apply_academic_layout(fig_v, height=340)
            st.plotly_chart(fig_v, use_container_width=True)

        with col_b:
            fig_q = go.Figure()
            for comm in selected_comms:
                sub = w_filt[w_filt["commodity"] == comm]
                fig_q.add_trace(
                    go.Scatter(
                        x=sub["week_end"],
                        y=sub["quantity_sum"],
                        mode="lines",
                        name=f"{comm} Weekly Arrivals",
                        line={"color": COLORS[comm], "width": 1.5},
                        connectgaps=False,
                    )
                )
            fig_q.update_layout(title="Weekly Market Arrivals (Un-imputed CEDA Quantities)", yaxis_title="Quantity")
            _apply_academic_layout(fig_q, height=340)
            st.plotly_chart(fig_q, use_container_width=True)

        st.subheader("10-Year Commodity Volatility Comparison")
        st.dataframe(eda_df, use_container_width=True, hide_index=True)

    with tab2:
        st.subheader("How Weather Affects Prices 2–8 Weeks Later (Spearman & Shock Comparison)")
        st.markdown(
            "<div class='note-box'>"
            "<strong>Why weekly lags instead of same-day comparisons?</strong> Daily weather changes slowly from one day to the next, "
            "whereas extreme rain or heat stresses crops over <strong>2 to 8 weeks</strong> before arrivals fall and prices jump. "
            "Below we use two straightforward checks: <strong>Spearman rank correlation</strong> across 0–8 week lags, and a direct comparison of "
            "<strong>Weather Shock weeks (z &gt; 1)</strong> versus <strong>Normal weeks</strong> using the Mann–Whitney U test."
            "</div>",
            unsafe_allow_html=True,
        )

        outcome_choice = st.selectbox(
            "Select Market Outcome for Lead-Lag Spearman Check",
            options=["Modal Price (Rs/qtl)", "Weekly Arrivals (Tonnes/Qtl)", "4-Week Volatility (%)"],
            index=0,
        )
        outcome_map = {
            "Modal Price (Rs/qtl)": "modal_price_mean",
            "Weekly Arrivals (Tonnes/Qtl)": "quantity_sum",
            "4-Week Volatility (%)": "volatility_4w_cv",
        }
        target_col = outcome_map[outcome_choice]

        sp_view = spearman_df[
            (spearman_df["outcome_col"] == target_col)
            & (spearman_df["commodity"].isin(selected_comms))
        ].copy()

        fig_sp = make_subplots(
            rows=1,
            cols=2,
            subplot_titles=("Rainfall Anomaly Lead (Weeks Before)", "Max Temp Anomaly Lead (Weeks Before)"),
            shared_yaxes=True,
        )
        for col_idx, w_col in enumerate(("rainfall_anomaly_mm", "temp_max_anomaly_c"), start=1):
            sub_w = sp_view[sp_view["weather_col"] == w_col]
            for comm in selected_comms:
                sub_c = sub_w[sub_w["commodity"] == comm].sort_values("lag_weeks")
                fig_sp.add_trace(
                    go.Bar(
                        x=[f"{int(k)}w" for k in sub_c["lag_weeks"]],
                        y=sub_c["spearman_rho"],
                        name=comm if col_idx == 1 else f"{comm} ",
                        showlegend=(col_idx == 1),
                        marker_color=COLORS[comm],
                        text=[f"{r:+.2f}{'*' if s else ''}" for r, s in zip(sub_c["spearman_rho"], sub_c["significant_5pct"])],
                        textposition="outside",
                    ),
                    row=1,
                    col=col_idx,
                )
        fig_sp.add_hline(y=0, line_color="#64748b", line_width=1)
        fig_sp.update_layout(
            title=f"Spearman Rank Correlation (* p < 0.05): Weather Shock -> {outcome_choice}",
            barmode="group",
        )
        fig_sp.update_yaxes(title_text="Spearman rho", row=1, col=1)
        _apply_academic_layout(fig_sp, height=400)
        st.plotly_chart(fig_sp, use_container_width=True)

        st.subheader("Weather Shock Weeks (z > 1) vs. Normal Weeks: Future Prices & Arrivals")
        shock_filter = st.selectbox(
            "Shock Definition",
            options=shock_df["shock_definition"].unique().tolist(),
            index=2,  # Heat Stress Week default to highlight Tomato +19.7% at +4w
        )
        sh_view = shock_df[
            (shock_df["shock_definition"] == shock_filter)
            & (shock_df["commodity"].isin(selected_comms))
        ].copy()
        st.dataframe(sh_view, use_container_width=True, hide_index=True)

        st.subheader("Weekly Karnataka Weather Anomaly Timeline (Calibrated Strictly on 2016–2024)")
        w_unique = w_filt[w_filt["commodity"] == selected_comms[0]].copy()
        fig_w = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.1)
        fig_w.add_trace(
            go.Bar(
                x=w_unique["week_end"],
                y=w_unique["rainfall_zscore"],
                name="Rainfall Z-Score",
                marker_color=COLORS["Rain"],
            ),
            row=1,
            col=1,
        )
        fig_w.add_trace(
            go.Scatter(
                x=w_unique["week_end"],
                y=w_unique["temp_max_zscore"],
                mode="lines",
                name="Max Temp Z-Score",
                line={"color": COLORS["Heat"], "width": 1.6},
            ),
            row=2,
            col=1,
        )
        fig_w.add_hline(y=1.0, line_dash="dot", line_color="#dc2626", row=1, col=1)
        fig_w.add_hline(y=1.0, line_dash="dot", line_color="#dc2626", row=2, col=1)
        fig_w.update_yaxes(title_text="Rain Z-Score", row=1, col=1)
        fig_w.update_yaxes(title_text="Temp Z-Score", row=2, col=1)
        _apply_academic_layout(fig_w, height=410)
        st.plotly_chart(fig_w, use_container_width=True)

    with tab3:
        st.subheader("10-Year Consumer Inflation vs. Wholesale Mandi Prices (2016–2025)")
        st.markdown(
            "<div class='note-box'>"
            "<strong>Wholesale-to-Retail Pass-Through:</strong> Compares monthly Karnataka Agmarknet wholesale prices (Rs/quintal) "
            "against official MoSPI Base 2012=100 item-level retail CPI indices for Tomato and Onion across 2016–2025."
            "</div>",
            unsafe_allow_html=True,
        )
        for comm in selected_comms:
            cpi_col = "tomato_cpi_index" if comm == "Tomato" else "onion_cpi_index"
            sub_m = m_filt[m_filt["commodity"] == comm].copy()
            fig_c = make_subplots(specs=[[{"secondary_y": True}]])
            fig_c.add_trace(
                go.Scatter(
                    x=sub_m["year_month"],
                    y=sub_m["modal_price_mean"],
                    mode="lines",
                    name=f"{comm} Wholesale (Rs/qtl)",
                    line={"color": COLORS[comm], "width": 2.0},
                ),
                secondary_y=False,
            )
            fig_c.add_trace(
                go.Scatter(
                    x=sub_m["year_month"],
                    y=sub_m[cpi_col],
                    mode="lines",
                    name=f"{comm} Retail CPI (Base 2012=100)",
                    line={"color": COLORS["Rain"], "width": 1.8, "dash": "dash"},
                ),
                secondary_y=True,
            )
            fig_c.update_layout(title=f"{comm}: Monthly Wholesale Price vs. MoSPI Item CPI")
            fig_c.update_yaxes(title_text="Wholesale (Rs/qtl)", secondary_y=False)
            fig_c.update_yaxes(title_text="CPI Index (2012=100)", secondary_y=True)
            _apply_academic_layout(fig_c, height=350)
            st.plotly_chart(fig_c, use_container_width=True)

        st.subheader("MoSPI Item-Level CPI Summary (Recent Months First)")
        cpi_disp = cpi_items_df.sort_values("year_month", ascending=False).head(24)
        st.dataframe(cpi_disp, use_container_width=True, hide_index=True)

    with tab4:
        st.subheader("2025 Out-of-Sample Weekly Forecast Evaluation (Model A vs. Model B)")
        st.markdown(
            "<div class='note-box'>"
            "<strong>Trained on 2016–2024 (~465 weeks), Tested on 2025 Jan–Oct (44 weeks):</strong> "
            "Model A uses only lagged prices, arrivals, and 2016–2024 seasonal averages. "
            "Model B adds 1–4 week lagged rainfall &amp; temperature anomalies. "
            "On <strong>Tomato</strong>, Ridge (Model A) beats Naive by <strong>15.8% RMSE</strong>. "
            "On <strong>Onion</strong>, Random Forest + Weather (Model B) achieves the best score and improves over both Naive and Model A."
            "</div>",
            unsafe_allow_html=True,
        )

        m_view = metrics_df[metrics_df["commodity"].isin(selected_comms)].copy()
        st.dataframe(m_view, use_container_width=True, hide_index=True)

        f_comm = st.selectbox("Select Commodity for 2025 Forecast Plot", options=selected_comms, index=0)
        c_preds = preds_df[preds_df["commodity"] == f_comm].copy()
        best_a = (
            metrics_df[(metrics_df["commodity"] == f_comm) & (metrics_df["feature_set"] == "Model A (No Weather)")]
            .sort_values("rmse")
            .iloc[0]["model_name"]
        )
        best_b = (
            metrics_df[(metrics_df["commodity"] == f_comm) & (metrics_df["feature_set"] == "Model B (+ Weather)")]
            .sort_values("rmse")
            .iloc[0]["model_name"]
        )

        naive_p = c_preds[c_preds["model_name"] == "Naive (Last Week)"].sort_values("week_end")
        a_p = c_preds[(c_preds["feature_set"] == "Model A (No Weather)") & (c_preds["model_name"] == best_a)].sort_values("week_end")
        b_p = c_preds[(c_preds["feature_set"] == "Model B (+ Weather)") & (c_preds["model_name"] == best_b)].sort_values("week_end")

        fig_f = go.Figure()
        fig_f.add_trace(
            go.Scatter(
                x=naive_p["week_end"],
                y=naive_p["actual_price"],
                mode="lines+markers",
                name="Actual 2025 Price",
                line={"color": "#111827", "width": 2.3},
                marker={"size": 4},
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=naive_p["week_end"],
                y=naive_p["predicted_price"],
                mode="lines",
                name="Naive (Last Week)",
                line={"color": COLORS["Muted"], "width": 1.6, "dash": "dot"},
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=a_p["week_end"],
                y=a_p["predicted_price"],
                mode="lines",
                name=f"Best Model A: {best_a}",
                line={"color": COLORS["Tomato"] if f_comm == "Tomato" else COLORS["Onion"], "width": 1.9, "dash": "dash"},
            )
        )
        fig_f.add_trace(
            go.Scatter(
                x=b_p["week_end"],
                y=b_p["predicted_price"],
                mode="lines",
                name=f"Best Model B (+ Weather): {best_b}",
                line={"color": COLORS["Rain"], "width": 1.9},
            )
        )
        fig_f.update_layout(
            title=f"{f_comm}: 2025 Out-of-Sample Weekly Predictions (Jan–Oct 2025)",
            yaxis_title="Modal Price (Rs/qtl)",
        )
        _apply_academic_layout(fig_f, height=390)
        st.plotly_chart(fig_f, use_container_width=True)

        st.subheader(f"{f_comm}: Top Feature Drivers in Model B (+ Weather)")
        imp_col1, imp_col2 = st.columns([1.2, 1.0])
        imp_sub = imp_df[imp_df["commodity"] == f_comm].copy()
        with imp_col1:
            imp_m = st.selectbox("Tree Model", options=["Random Forest", "XGBoost"], index=1)
            top_feats = imp_sub[imp_sub["model_name"] == imp_m].head(12).iloc[::-1]
            fig_imp = go.Figure(
                go.Bar(
                    x=top_feats["importance_pct"],
                    y=top_feats["feature"],
                    orientation="h",
                    marker_color=[
                        COLORS["Rain"] if g.startswith("Weather") else COLORS["Neutral"]
                        for g in top_feats["feature_group"]
                    ],
                )
            )
            fig_imp.update_layout(
                title=f"Top 12 Predictors ({imp_m}, Green = Weather Lags)",
                xaxis_title="Relative Importance (%)",
            )
            _apply_academic_layout(fig_imp, height=360, bottom_margin=55)
            st.plotly_chart(fig_imp, use_container_width=True)

        with imp_col2:
            grp_summary = (
                imp_sub.groupby(["model_name", "feature_group"], as_index=False)["importance_pct"]
                .sum()
                .sort_values(["model_name", "importance_pct"], ascending=[True, False])
            )
            grp_summary["importance_pct"] = grp_summary["importance_pct"].round(2)
            st.markdown("**Share of Feature Importance by Group (%)**")
            st.dataframe(grp_summary, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()
