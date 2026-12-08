# RV COLLEGE OF ENGINEERING
**DEPARTMENT OF COMPUTER SCIENCE AND ENGINEERING**  
**EXPERIENTIAL LEARNING REPORT**

## WEATHER SHOCKS AND VEGETABLE PRICE VOLATILITY IN INDIA
### A 10-Year Weekly Statistical and Machine Learning Study of Wholesale Tomato and Onion Prices in Karnataka (2016–2025)

**Course:** HS251TA | Principles of Management and Economics  
**Semester / Branch:** V Semester • CSE • Academic Year 2026–27  

| Team Member | University Serial Number |
| :--- | :--- |
| Akashgouda G Kopparad | 1RV24CS023 |
| Aditya R Devadiga | 1RV24CS017 |
| Abhishek Y S | 1RV24CS014 |

**Faculty In-charge:** Dr. C. Bindu Ashwini  
**Institution:** RV College of Engineering (RVCE), Bengaluru  

---

## Abstract

Vegetable prices in India experience frequent, sharp fluctuations driven by seasonal harvest cycles, weather shocks, perishability, transport bottlenecks, and broader food inflation. This project investigates how abnormal rainfall and heat affect wholesale tomato and onion prices and market arrivals in Karnataka, and evaluates whether incorporating multi-week weather anomalies improves out-of-sample price forecasting. Covering a 10-year window from **January 2016 to October 2025**, the study integrates daily CEDA Agmarknet wholesale prices and arrival quantities, daily Open-Meteo historical weather observations averaged across eight Karnataka agricultural hubs, and official monthly MoSPI item-level Consumer Price Index (CPI, Base 2012 = 100) series into a clean **weekly panel (514 weeks per commodity)**.

Instead of fragile linear regressions, weather transmission is evaluated using two transparent, non-parametric methods: **Lagged Spearman Rank Correlations (0–8 weeks)** and **Weather Shock vs. Normal Week comparisons (Mann–Whitney U test)**. Forecasting is assessed chronologically by training on nine years (**2016–2024**, 470 weeks) and testing on **January–October 2025** (44 weeks) across a **Naive (Last Week)** benchmark, **Ridge Regression**, **Random Forest**, and **XGBoost**, comparing **Model A (No Weather)** against **Model B (+ Weather)**.

Over the 10-year period, tomato exhibited substantially higher price volatility (**70.9%** overall coefficient of variation; **15.93%** 4-week rolling CV) than onion (**53.8%** overall CV; **8.15%** 4-week rolling CV). Strong wholesale-to-retail pass-through was observed against MoSPI item CPI (Pearson $r = 0.8555$ for tomato and $r = 0.9677$ for onion). Lagged weather analysis confirmed distinct crop-specific mechanisms: heat anomalies significantly reduced tomato arrivals 2–8 weeks later ($\rho = -0.103$ to $-0.202, p < 0.05$) and elevated tomato prices 3–8 weeks later ($\rho = +0.087$ to $+0.208, p < 0.05$), with prices averaging **+19.70% higher** four weeks after a heat-stress week (₹1,680.07/qtl vs. ₹1,403.56/qtl, $p = 0.0473$). Conversely, excess rainfall significantly elevated onion prices across 0–8 week lags ($\rho = +0.091$ to $+0.125, p < 0.05$). In 2025 out-of-sample forecasting, Machine Learning outperformed the Naive benchmark for **both** commodities: **Ridge (Model A)** reduced tomato RMSE by **15.84%** (₹156.07 vs. ₹185.45/qtl), while **Random Forest + Weather (Model B)** achieved the best accuracy for onion (RMSE ₹217.68/qtl, MAPE **7.64%**), outperforming both Naive and Model A without weather. Findings are presented through an interactive four-tab Streamlit decision-support dashboard.

**Keywords:** vegetable price volatility, weather shocks, tomato, onion, market arrivals, Spearman lag correlation, Mann–Whitney U test, machine learning forecasting, CPI pass-through, agricultural supply-chain management.

---

## 1. Introduction

Agricultural commodity markets in India are heavily exposed to seasonal production cycles, climate variability, and post-harvest supply-chain frictions. Abnormal rainfall or prolonged heat waves can damage standing crops, delay harvesting, degrade produce quality, and disrupt road transportation to wholesale mandis. When arrivals shrink unexpectedly, wholesale prices surge rapidly and pass through to household food budgets.

Comparing **tomato** and **onion** offers a classic management and economics case study because the two staple vegetables differ fundamentally in **perishability and storability**. Tomato is highly perishable, with a shelf life of only a few days under ambient conditions, meaning supply disruptions translate almost immediately into sharp price swings. Onion, by contrast, can be cured and stored for several months, allowing inventories to buffer routine supply fluctuations—though unseasonal rainfall can still cause moisture damage, rotting, and transport bottlenecks.

During early exploration, a 1-year daily prototype revealed two core limitations: one year of data was insufficient for Machine Learning models to learn multi-year seasonal patterns, and daily temperatures changed too little from one day to the next for weather to outperform a naive yesterday-price baseline. To address these limitations rigorously, the completed study spans **10 years of weekly data (2016–2025)** for Karnataka, capturing multiple monsoon, summer, and winter cycles and evaluating out-of-sample performance across ten months of 2025.

---

## 2. Problem Definition

### 2.1 Problem Statement
This study addresses three interconnected questions relevant to agricultural economics and supply-chain management:
1. How does price volatility differ over a 10-year horizon between a perishable vegetable (tomato) and a semi-storable vegetable (onion) in Karnataka, and how closely do wholesale mandi prices pass through to retail inflation?
2. Are weekly rainfall and temperature anomalies statistically linked to subsequent changes in mandi arrivals and wholesale prices across multi-week crop lags (0–8 weeks)?
3. When trained on nine years of weekly data (2016–2024) without future data leakage, do Machine Learning models outperform a Naive (Last Week) benchmark in 2025, and does adding lagged weather features improve forecast accuracy?

From a management perspective, wholesalers, cold-chain operators, retail chains, and state procurement agencies need reliable early-warning indicators to plan buffer stocks, sourcing calendars, and pricing strategies before extreme spikes reach consumers.

### 2.2 Background Information (Literature Review)
Recent Indian macroeconomic and agricultural studies highlight the recurring role of horticultural shocks in headline food inflation:
- **Singh and Shandilya (2025)**, published in the *Reserve Bank of India (RBI) Bulletin* covering April 2014–March 2024, examine weather anomalies and price volatility across major Indian vegetables (tomato, onion, and potato), showing that irregular weather patterns and supply-chain rigidities amplify inflation spikes.
- Multi-year studies of Indian agricultural commodities (2010–2022) further emphasize that vegetable prices follow strong seasonal harvest cycles alongside episodic supply shocks, underscoring the need to separate normal seasonal fluctuations from genuine weather anomalies.

Building on this literature, the present study constructs a dedicated 10-year weekly dataset for Karnataka, calibrates weather anomalies strictly on historical training years, replaces fragile linear regressions with robust non-parametric lag tests, and runs a controlled **Model A (No Weather)** vs. **Model B (+ Weather)** forecasting comparison on unseen 2025 data.

---

## 3. Objectives

### 3.1 Primary Objectives
1. Quantify and compare 10-year wholesale modal-price levels, rolling volatility, and market arrivals for tomato and onion in Karnataka (2016–2025).
2. Construct zero-leakage weekly rainfall and temperature anomalies and shock indicators calibrated strictly on the 2016–2024 historical baseline.
3. Measure multi-week lead-lag relationships between weather anomalies, mandi arrivals, and wholesale prices using Lagged Spearman Rank Correlations (0–8 weeks) and Weather Shock vs. Normal Week comparisons (Mann–Whitney U test).
4. Train and evaluate Ridge Regression, Random Forest, and XGBoost against a Naive (Last Week) baseline on unseen 2025 weekly prices under **Model A (No Weather)** and **Model B (+ Weather)**.

### 3.2 Secondary Objectives
1. Examine wholesale-to-retail inflation pass-through by linking monthly Karnataka mandi prices with official MoSPI item-level Tomato and Onion CPI (Base 2012 = 100).
2. Maintain strict data integrity by preserving missing source records (such as June–July 2024 arrival gaps and the post–October 2025 reporting cutoff) without fabricating values.
3. Deliver an interactive, four-tab Streamlit academic dashboard backed by automated zero-leakage validation tests.
4. Translate empirical findings into actionable procurement, buffer-stock, and early-warning insights for supply-chain managers.

---

## 4. Methodology

### 4.1 Approach
The project adopts a quantitative secondary-data time-series design. Daily wholesale market records and daily statewide weather readings are aggregated into **Monday–Sunday (`W-SUN`) weekly panels**, producing **514 weeks per commodity (1,028 rows total)** spanning January 2016 through October 2025, alongside a **236-row monthly panel** aligned with official item-level retail CPI.

Weekly aggregation solves two issues present in daily agricultural data: it smooths out day-to-day mandi reporting noise, and it matches the real biological and logistics horizon over which heat stress and excess rainfall affect crop yields and arrivals. All preprocessing, baseline estimation, and forecasting follow a strict chronological split—**Train: 2016–2024 (470 weeks)** and **Test: January–October 2025 (44 weeks)**—guaranteeing zero future data leakage.

### 4.2 Analytical Workflow

| Stage | Procedure | Output |
| :--- | :--- | :--- |
| **1. Data Acquisition** | Collect 10-year daily tomato and onion prices & arrivals from CEDA Agmarknet, daily weather for 8 Karnataka hubs from Open-Meteo, and monthly item CPI from MoSPI. | Standardized raw historical tables |
| **2. Weekly Aggregation** | Group daily observations into Monday–Sunday weeks without imputing missing arrival periods or fabricating unavailable months. | Clean 10-year weekly and monthly master panels |
| **3. Zero-Leakage Weather Features** | Compute week-of-year (1–52) rainfall and temperature means and standard deviations strictly on 2016–2024; calculate anomalies, z-scores, and shock flags (`z > 1.0`). | Causal weekly weather shock indicators |
| **4. Volatility & CPI Analysis** | Compute overall CV, 4-week and 8-week rolling CV, week-over-week returns, and wholesale-vs-CPI pass-through correlations. | Commodity comparison metrics and charts |
| **5. Non-Parametric Weather Tests** | Compute Lagged Spearman Rank Correlations across 0–8 week lags and compare Shock vs. Normal weeks (+2 and +4 weeks ahead) via Mann–Whitney U tests. | Lead-lag correlation and shock-impact tables |
| **6. ML Forecasting (A vs. B)** | Train Ridge, Random Forest, and XGBoost on 2016–2024 using strictly lagged ($\ge 1$ week) features and evaluate on 44 unseen 2025 weeks against Naive persistence. | RMSE, MAE, MAPE, $R^2$, predictions, and feature importance |
| **7. Verification & Dashboard** | Run automated data-integrity and leakage tests and present findings through a 4-tab Streamlit dashboard. | Verified software prototype |

---

## 5. Project Execution

### 5.1 Evolution from First Draft to Final Design
An early prototype explored a 1-year daily window (FY 2024–25) tested across three dry months (January–March 2025) using Ordinary Least Squares (OLS) with HAC standard errors. Evaluation revealed three practical limitations: (i) 1 year was too short for ML models to generalize, allowing a naive yesterday-price rule to win; (ii) daily temperature barely changes from one day to the next; and (iii) econometric OLS/HAC regressions were sensitive to extreme price spikes and opaque for operational stakeholders.

To resolve these gaps, the final implementation expanded the dataset to **10 years (2016–2025)**, shifted to **weekly frequency**, extended out-of-sample testing across **10 months of 2025** (covering winter, summer, and monsoon regimes), and replaced OLS/HAC with transparent **Lagged Spearman Correlations**, **Mann–Whitney U Shock Comparisons**, and **Tree Feature Importance**.

### 5.2 Implementation Details
- **Weather Aggregation:** Daily precipitation, maximum temperature, and minimum temperature were fetched for eight representative Karnataka hubs—**Bengaluru, Kolar, Mysuru, Hubballi-Dharwad, Davangere, Shivamogga, Belagavi, and Kalaburagi**—and averaged daily before weekly aggregation.
- **Controlled Feature Ablation (Model A vs. Model B):**
  - **Model A (No Weather — 17 features):** Lagged modal prices (1, 2, 3, 4, and 8 weeks), trailing 4-week and 8-week price averages and volatility, 1-week price momentum, lagged arrival volumes, lagged price spread, cyclical week-of-year encodings, and 2016–2024 seasonal weekly price averages.
  - **Model B (+ Weather — 36 features):** All Model A features plus 1–4 week lagged rainfall anomalies, max-temperature anomalies, z-scores, cumulative 4-week rainfall, rainy-day counts, and recent weather-shock indicators.
- **Pipeline Hygiene:** Median imputation and feature scaling were encapsulated inside scikit-learn pipelines fitted strictly on training data (`2016–2024`).

---

## 6. Tools and Techniques Used

### 6.1 Tools

| Tool / Library | Role in the Project |
| :--- | :--- |
| **Python** | Primary language for automated data acquisition, weekly aggregation, statistical testing, forecasting, and dashboard logic. |
| **pandas & NumPy** | Time-series resampling, calendar alignment, missing-value preservation, and rolling volatility computation. |
| **SciPy** | Non-parametric statistical testing (Spearman rank correlation and two-sided Mann–Whitney U tests). |
| **scikit-learn** | Preprocessing pipelines, cross-validated Ridge Regression, Random Forest Regression, and forecast error metrics. |
| **XGBoost** | Regularized gradient-boosted decision trees for non-linear weekly price forecasting and feature importance extraction. |
| **Matplotlib, Plotly & Streamlit** | Static publication figures and an interactive four-tab academic dashboard. |
| **pytest** | Automated verification of raw schemas, un-imputed gaps, zero future leakage, and output consistency. |
| **CEDA, Open-Meteo & MoSPI APIs** | Official public sources of Karnataka wholesale mandi records, historical weather archives, and item-level CPI. |

### 6.2 Analytical Techniques
- **Coefficient of Variation (CV %) & Rolling Volatility:** Measures relative price dispersion across the full 10-year window and across rolling 4-week and 8-week windows.
- **Lagged Spearman Rank Correlation (0–8 Weeks):** Measures monotonic association between weather anomalies at week $t - k$ and arrivals or prices at week $t$ using rank order, preventing extreme price spikes from distorting results.
- **Mann–Whitney U Test (Shock vs. Normal Weeks):** Non-parametric test comparing future price distributions after weather-shock weeks (`z > 1.0`) against normal weeks without assuming normally distributed prices.
- **Naive (Last Week) Baseline:** Predicts $\hat{y}_t = y_{t-1}$ as the benchmark that every Machine Learning model must beat.
- **Ridge Regression:** Linear regression with L2 penalty (`RidgeCV`) to stabilize coefficients across correlated weekly price lags.
- **Random Forest & XGBoost:** Tree ensembles that capture non-linear weather thresholds and provide transparent relative feature importance scores.

---

## 7. Partial Results and Data Checks

### 7.1 Data Coverage (2016–2025)

| Coverage Measure | Tomato | Onion |
| :--- | :---: | :---: |
| Raw daily price records (Jan 2016 – Oct 30, 2025) | 3,548 days | 3,396 days |
| Raw daily arrival records (Jan 2016 – Oct 30, 2025) | 3,480 days | 3,339 days |
| Total weekly panel observations | 514 weeks | 514 weeks |
| Training weeks (2016–2024) / Test weeks (Jan–Oct 2025) | 470 / 44 | 470 / 44 |
| Observed weekly price / arrival coverage | 513 / 504 weeks | 509 / 504 weeks |
| Mean weekly arrival quantity (reported weeks) | 12,193.6 | 18,470.9 |
| Total reported arrivals (2016–2025) | 6,145,567.0 | 9,309,339.8 |
| Identified weather-shock weeks (`Rain or Heat z > 1`) | 165 weeks | 165 weeks |
| Raw Open-Meteo weather days (2016–2025, 8-hub mean) | 3,653 days | 3,653 days |
| Official MoSPI Item CPI months (published / total) | 117 / 120 | 117 / 120 |

*Data Honesty Note:* CEDA Agmarknet arrival quantities were unavailable for June–July 2024, and daily wholesale reporting concluded on October 30, 2025. Both gaps were intentionally preserved as missing rather than imputed or fabricated.

### 7.2 Automated Validation Checks
Three automated verification suites were executed alongside headless dashboard checks:
1. **Raw Schema & Honest-Gap Check:** Verified all six multi-year source datasets, confirmed no fabricated post–October 2025 entries, and confirmed June–July 2024 arrivals remained un-imputed.
2. **Adversarial Zero-Leakage Check:** Deliberately injected extreme synthetic values (`+999 mm` rainfall, `+55 °C` temperature, and `₹99,999` prices) into 2025 test rows and verified that **zero** 2016–2024 weather baselines, z-scores, lagged features, or seasonal averages changed.
3. **Output & Dashboard Check:** Verified valid correlation bounds, finite ML metrics across all 44 test weeks, generation of all four static figures, absence of obsolete econometric artifacts, and exception-free rendering of all four dashboard tabs.

---

## 8. Results and Discussion

### 8.1 Final Results

#### A. 10-Year Price and Volatility Comparison (2016–2025 Weekly)

| Metric | Tomato | Onion |
| :--- | :---: | :---: |
| Mean weekly modal price (₹/quintal) | ₹1,471.64 | ₹1,703.98 |
| Median weekly modal price (₹/quintal) | ₹1,169.26 | ₹1,509.61 |
| Standard deviation of weekly price (₹/quintal) | ₹1,043.44 | ₹916.73 |
| Minimum weekly modal price (₹/quintal) | ₹350.58 | ₹633.91 |
| Maximum weekly modal price (₹/quintal) | ₹7,483.12 | ₹6,793.10 |
| **Full-period Coefficient of Variation (CV)** | **70.9%** | **53.8%** |
| **Mean 4-week rolling CV** | **15.93%** | **8.15%** |
| **Mean 8-week rolling CV** | **26.05%** | **12.32%** |
| Std. dev. of week-over-week price returns | 18.02% | 10.79% |

Tomato displayed sharply higher dispersion across every metric—nearly double Onion's short-term 4-week and 8-week rolling volatility—reflecting its high perishability and lack of warehouse buffering.

#### B. Wholesale-to-Retail Inflation Pass-Through (MoSPI Item CPI)
Across the 10-year monthly series, Karnataka wholesale mandi prices tracked official national item-level retail CPI tightly:
- **Tomato** (`115` paired months): Mean CPI index **173.91** (average YoY inflation **12.94%**); wholesale–CPI Pearson $r = \mathbf{0.8555}$, Spearman $\rho = \mathbf{0.7982}$.
- **Onion** (`114` paired months): Mean CPI index **220.37** (average YoY inflation **11.57%**); wholesale–CPI Pearson $r = \mathbf{0.9677}$, Spearman $\rho = \mathbf{0.9506}$.

#### C. Lagged Spearman Weather-to-Market Relationships (0–8 Weeks)

| Commodity & Weather Driver | Market Outcome | Lag 0w | Lag 2w | Lag 4w | Lag 6w | Lag 8w | Key Pattern |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Tomato — Max Temp Anomaly** | **Weekly Arrivals** | −0.057 | **−0.103*** | **−0.151*** | **−0.201*** | **−0.202*** | Significant drop 2–8 weeks later |
| **Tomato — Max Temp Anomaly** | **Modal Price** | +0.004 | +0.050 | **+0.109*** | **+0.153*** | **+0.208*** | Significant price surge 3–8 weeks later |
| **Onion — Rainfall Anomaly** | **Modal Price** | **+0.123*** | **+0.097*** | **+0.092*** | **+0.116*** | **+0.125*** | Significant price rise across 0–8 weeks |

*(\* denotes statistically significant at $p < 0.05$.)*

#### D. Weather Shock Weeks vs. Normal Weeks (Mann–Whitney U Test)

| Commodity | Shock Definition | Outcome Metric | Shock Mean | Normal Mean | % Diff vs. Normal | Mann–Whitney $p$ | Significant? |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tomato** | Heat Stress (`Temp Max z > 1`) | **Price +4 Weeks** | **₹1,680.07** | **₹1,403.56** | **+19.70%** | **0.0473** | **Yes** |
| **Tomato** | Any Weather Shock (`z > 1`) | Price +4 Weeks | ₹1,595.92 | ₹1,403.56 | +13.71% | 0.0816 | Marginal |
| **Tomato** | Heavy Rain (`Rain z > 1`) | Price +4 Weeks | ₹1,510.18 | ₹1,403.56 | +7.60% | 0.4038 | No |
| **Onion** | Heavy Rain (`Rain z > 1`) | Price +4 Weeks | ₹1,785.55 | ₹1,722.64 | +3.65% | 0.2193 | No |

#### E. 2025 Out-of-Sample Weekly Forecast Performance (44 Test Weeks)

| Commodity | Feature Set | Model | RMSE (₹/qtl) | MAE (₹/qtl) | MAPE (%) | $R^2$ | vs. Naive RMSE |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tomato** | Baseline | Naive (Last Week) | 185.45 | 129.80 | 9.36% | 0.8418 | 0.00% |
| **Tomato** | **Model A (No Weather)** | **Ridge** *(Best)* | **156.07** | **112.15** | **8.46%** | **0.8880** | **−15.84%** |
| **Tomato** | Model A (No Weather) | Random Forest | 188.33 | 145.65 | 11.11% | 0.8369 | +1.55% |
| **Tomato** | Model A (No Weather) | XGBoost | 235.10 | 167.01 | 12.73% | 0.7458 | +26.77% |
| **Tomato** | Model B (+ Weather) | Ridge | 204.96 | 159.87 | 12.59% | 0.8068 | +10.52% |
| **Tomato** | Model B (+ Weather) | Random Forest | 193.06 | 149.89 | 11.28% | 0.8286 | +4.10% |
| **Tomato** | Model B (+ Weather) | XGBoost | 226.27 | 173.65 | 13.15% | 0.7645 | +22.01% |
| **Onion** | Baseline | Naive (Last Week) | 218.45 | 155.21 | 7.84% | 0.7930 | 0.00% |
| **Onion** | Model A (No Weather) | Ridge | 255.91 | 179.84 | 8.91% | 0.7159 | +17.15% |
| **Onion** | Model A (No Weather) | Random Forest | 218.41 | 148.40 | 7.74% | 0.7931 | −0.02% |
| **Onion** | Model A (No Weather) | XGBoost | 259.10 | 172.17 | 8.71% | 0.7088 | +18.61% |
| **Onion** | Model B (+ Weather) | Ridge | 254.60 | 184.59 | 9.28% | 0.7188 | +16.55% |
| **Onion** | **Model B (+ Weather)** | **Random Forest** *(Best)* | **217.68** | **145.82** | **7.64%** | **0.7945** | **−0.35%** |
| **Onion** | Model B (+ Weather) | XGBoost | 231.45 | 165.92 | 8.42% | 0.7676 | +5.95% |

**Feature Importance Summary (Model B + Weather):** In Random Forest, lagged price and volatility features accounted for **96.36%** (tomato) and **98.00%** (onion) of split importance, while weather lags contributed **2.48%** (tomato) and **1.42%** (onion). In XGBoost, weather features received a larger share—**10.08%** for tomato and **8.27%** for onion—confirming that boosted trees actively split on lagged weather anomalies alongside recent price dynamics.

---

### 8.2 Assessment of Research Hypotheses

| Research Hypothesis | Empirical Evidence (2016–2025 Weekly) | Assessment |
| :--- | :--- | :---: |
| **H1:** Tomato exhibits greater price volatility than onion due to perishability. | Tomato CV is **70.9%** (4w CV **15.93%**) vs. Onion **53.8%** (4w CV **8.15%**). | **Supported** |
| **H2:** Temperature anomalies are associated with lagged wholesale price movements. | Heat anomalies significantly cut tomato arrivals (2–8w) and raise prices (+19.7% at +4w, $p = 0.0473$). | **Supported (Tomato)** |
| **H3:** Rainfall anomalies are associated with wholesale price movements. | Excess rainfall significantly raises onion prices across 0–8 week lags ($\rho = +0.091$ to $+0.125, p < 0.05$). | **Supported (Onion)** |
| **H4:** Multi-year weekly ML models outperform the Naive baseline in 2025. | Ridge cuts tomato RMSE by **15.84%**; Random Forest (+Weather) beats Naive on onion. | **Supported (Both Crops)** |
| **H5:** Adding weather features improves short-horizon ML forecasting over price history alone. | Improved Onion accuracy (Model B RF beats Model A RF and Naive); did not improve 1-week Tomato forecast beyond Ridge momentum. | **Partially Supported (Onion)** |

---

### 8.3 Discussion
The empirical findings align closely with agricultural economics theory:
1. **Biological vs. Logistics Transmission:** Heat stress impairs tomato flowering and fruit set in the field, creating an unmistakable delayed supply crunch—arrivals dip first (2–8 weeks) and prices climb shortly thereafter (3–8 weeks). By contrast, onion is already cured and stored, so excess rainfall disrupts immediate drying, storage quality, and mandi transport, lifting prices within 0–2 weeks.
2. **Horizon Alignment in Forecasting:** Because rainfall affects onion prices within 1–2 weeks, 1–4 week lagged weather inputs directly enhanced Random Forest accuracy on 1-week-ahead onion forecasts. For tomato, because heat shocks peak 4–8 weeks later, immediate 1-week price dynamics are already embedded in recent price momentum and 9-year seasonal averages, allowing regularized Ridge Regression (Model A) to cut RMSE by **15.84%** without overfitting noisy short-lag rainfall terms.
3. **Management Relevance:** Procurement teams and state price-stabilization funds should not react only after retail CPI jumps. Tracking Karnataka weekly temperature anomalies provides a **4-to-8-week early-warning signal** for tomato tightening, while excess rainfall anomalies provide an **immediate 0-to-2-week alert** for onion logistics stress.

---

## 9. Prototype (Software)

### 9.1 Prototype Description
The analytical workflow is packaged into an interactive **Streamlit academic dashboard** featuring a clean, light academic layout, sidebar filters for commodity and year window (2016–2025), and **four focused tabs**:
1. **Tab 1 — Overview & Volatility:** 10-year weekly modal price curves (marking the 2025 test boundary), 4-week rolling volatility trends, un-imputed weekly mandi arrivals, and summary volatility KPIs.
2. **Tab 2 — Weather Shocks & Lag Analysis:** Interactive Lagged Spearman Correlation charts across 0–8 weeks (selectable for Modal Price, Arrivals, or Volatility), Shock-vs-Normal comparison tables, and 2016–2025 rainfall and temperature z-score timelines.
3. **Tab 3 — CPI (Tomato & Onion):** Dual-axis 10-year monthly comparison of Karnataka wholesale prices against MoSPI Base 2012 = 100 item-level retail CPI, plus recent monthly CPI YoY and MoM tables.
4. **Tab 4 — Forecast Check (2025 Model A vs. B):** Complete 2025 metric comparison table, interactive Actual vs. Naive vs. Best Model A vs. Best Model B weekly forecast plots, and Tree Feature Importance breakdowns.

### 9.2 Development Process & Testing
The software was developed modularly across four stages—multi-year data retrieval, weekly master aggregation, statistical/ML analysis, and Streamlit visualization—with full response caching to respect API rate limits. Verification combined automated checkpoints covering schema fidelity, honest missing-data handling, and zero-leakage guarantees with headless Streamlit application testing confirming zero runtime exceptions across all four tabs, six interactive tables, and nine Plotly visualizations.

---

## 10. Conclusion

### 10.1 Summary
Upgrading the study to a **10-year weekly framework (2016–2025)** resolved both early data-scarcity and daily-noise limitations while maintaining complete statistical rigor and zero future leakage:
- **Volatility:** Tomato (**70.9% CV**) is substantially more volatile than Onion (**53.8% CV**), and both transmit strongly into national retail CPI ($r = 0.8555$ and $r = 0.9677$).
- **Weather Transmission:** Without relying on complex econometric regressions, Lagged Spearman Correlations and Mann–Whitney U tests proved that **heat stress reduces tomato arrivals 2–8 weeks later and raises prices +19.70% four weeks later ($p = 0.0473$)**, whereas **excess rainfall lifts onion prices across 0–8 week lags ($p < 0.05$)**.
- **Forecasting:** Multi-year Machine Learning models outperformed the Naive (Last Week) baseline on unseen 2025 data for **both crops**—**Ridge (Model A)** reduced tomato error by **15.84%**, while **Random Forest + Weather (Model B)** achieved the lowest error for onion (**7.64% MAPE**).

### 10.2 Limitations and Future Scope
- **State-Level Aggregation:** Weather and mandi prices are averaged at the Karnataka state level; district-level modeling (e.g., isolating Kolar for tomato and Hubballi-Dharwad/Belagavi for onion) could capture localized micro-climate shocks even more sharply.
- **External Market Factors:** Interstate arrivals (such as Maharashtra onion flows into Karnataka), export bans, minimum export prices, and fuel/transport costs were not included as exogenous features.
- **Multi-Week Forecast Horizons:** Extending ML targets from 1-week-ahead to **4-week-ahead** and **6-week-ahead** horizons would align directly with the 4–8 week tomato heat-shock lag discovered in our Spearman analysis.

---

## 11. Visuals *(Figures to Insert from Your Dashboard / Analytical Charts)*
1. **Figure 1:** Karnataka Weekly Wholesale Prices & 4-Week Rolling Volatility for Tomato and Onion (2016–2025), showing the January 2025 out-of-sample split.
2. **Figure 2:** Lagged Spearman Rank Correlations (0–8 Weeks) linking Rainfall and Max-Temperature Anomalies to Tomato and Onion Modal Prices.
3. **Figure 3:** Monthly Karnataka Wholesale Modal Prices vs. MoSPI Base 2012 = 100 Item-Level Retail CPI (2016–2025).
4. **Figure 4:** 2025 Out-of-Sample Weekly Forecast Comparison — Actual Price vs. Naive (Last Week) vs. Best ML Model for Tomato and Onion.
5. **Figure 5:** Screenshot of the 4-Tab Streamlit Academic Dashboard (Forecast Check & Feature Importance view).

---

## 12. Outcome of the Work

| Outcome Category | Completed Output |
| :--- | :--- |
| **Data** | Clean 10-year (2016–2025) weekly (1,028 rows) and monthly (236 rows) integrated Karnataka panels combining CEDA Agmarknet, Open-Meteo weather, and MoSPI item-level CPI with zero fabricated gaps. |
| **Statistical Analysis** | Complete 0–8 week Lagged Spearman correlation matrices and Mann–Whitney U Weather Shock vs. Normal Week comparisons proving crop-specific heat and rainfall channels. |
| **Forecasting** | Zero-leakage 2025 out-of-sample evaluation of Naive, Ridge, Random Forest, and XGBoost under Model A (No Weather) and Model B (+ Weather), plus tree feature importance rankings. |
| **Software Prototype** | Interactive 4-tab Streamlit academic dashboard with dynamic filtering, Plotly charts, and summary KPIs. |
| **Validation** | Automated zero-leakage and data-integrity verification suite (3 passing checkpoints) plus headless Streamlit UI verification. |
| **Management Relevance** | Actionable early-warning lead times (4–8 weeks for tomato heat shocks; 0–2 weeks for onion rainfall shocks) to support procurement and inventory planning. |
| **Publication / Patent** | No publication or patent is claimed as an outcome of this experiential learning project. |

---

## References
1. **Singh, A., & Shandilya, S. (2025).** *Weather Anomalies and Vegetable Price Volatility in India.* Reserve Bank of India (RBI) Bulletin.
2. **Centre for Economic Data and Analysis (CEDA), Ashoka University.** *Agmarknet Wholesale Agricultural Prices and Market Arrivals API (Karnataka Tomato & Onion, 2016–2025).*
3. **Open-Meteo.** *Historical Weather Archive API (ERA5 Reanalysis, Daily Precipitation and Temperature for Karnataka Hubs, 2016–2025).*
4. **Ministry of Statistics and Programme Implementation (MoSPI), Government of India.** *Consumer Price Index (CPI) Item-Level Monthly Series (Base 2012 = 100, Tomato & Onion, 2016–2025).*
5. **Pedregosa, F., et al. (2011).** *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research, 12, 2825–2830.
6. **Chen, T., & Guestrin, C. (2016).** *XGBoost: A Scalable Tree Boosting System.* Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining.
