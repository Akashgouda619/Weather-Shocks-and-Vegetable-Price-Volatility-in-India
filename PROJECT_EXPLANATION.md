# Weather Shocks and Vegetable Price Volatility in India
### A 10-Year Weekly Case Study of Tomato vs. Onion in Karnataka (2016–2025)

**One-Line Summary:**  
> *"We analyze 10 years of weekly wholesale prices, mandi arrivals, weather anomalies, and retail consumer inflation in Karnataka to prove how rainfall and heat shocks drive vegetable price swings, and to show that Machine Learning can forecast 2025 weekly prices more accurately than simply copying last week's price."*

---

## 1. Objectives and Achievement Status

| # | Project Objective | Status | What We Found |
| :- | :--- | :---: | :--- |
| **1** | Measure and compare price volatility between a highly perishable crop (**Tomato**) and a semi-storable crop (**Onion**) in Karnataka over 10 years. | **Achieved** | Tomato is much more volatile (**70.9%** overall variation; **15.93%** 4-week rolling volatility) than Onion (**53.8%** overall variation; **8.15%** 4-week rolling volatility). |
| **2** | Test how rainfall and extreme heat affect mandi arrivals and wholesale prices over realistic crop timelines (0 to 8 weeks), using clear, non-technical statistical methods. | **Achieved** | Heat shocks reduce Tomato arrivals **2–8 weeks later** and raise Tomato prices **+19.7%** four weeks later. Heavy rainfall raises Onion prices within **0–2 weeks**. |
| **3** | Check wholesale-to-retail price transmission using official item-level consumer inflation data. | **Achieved** | Karnataka wholesale mandi prices and official retail inflation move closely together across the entire 2016–2025 decade. |
| **4** | Train leak-free weekly Machine Learning models on 9 years (2016–2024) and test whether adding weather beats both a No-Weather model and a Naive (Last Week) baseline in 2025. | **Achieved** | Machine Learning models beat the Naive baseline for **both crops** in 2025. Adding weather lags specifically improved forecast accuracy for Onion. |

---

## 2. How the Project Improved: First Draft vs. Current Final Version

| Aspect | First Draft | Current Final Version | Why This Upgrade Matters |
| :--- | :--- | :--- | :--- |
| **Time Span** | **1 year only** (April 2024 – March 2025). | **10 years** (2016 – 2025): 9 years (2016–2024) for training, and January–October 2025 for testing. | Gives Machine Learning enough multi-year seasonal history so it neither overfits nor underfits. |
| **Time Granularity** | **Daily data** (day-by-day prices and weather). | **Weekly data** (514 weeks per crop: 470 train weeks, 44 test weeks). | Today's and yesterday's temperatures are almost identical, so daily weather adds noise. Crops react to abnormal rain and heat over **weeks**, not in 24 hours. |
| **Test Season Coverage** | Tested only **3 dry months** (January–March 2025) with almost no rain. | Tested across **10 months of 2025** (January–October 2025), covering winter, summer, and monsoon seasons. | Evaluates models fairly across dry, hot, and rainy seasons. |
| **Statistical Method** | Econometric regressions (OLS and HAC), which rely on strict linear assumptions and are difficult to explain simply. | **Lagged Spearman Rank Correlation (0–8 weeks)** + **Weather Shock vs. Normal Weeks (Mann–Whitney U test)**. | Simple to explain, handles extreme vegetable price spikes naturally, and shows the exact multi-week timing of weather shocks. |
| **ML vs. Naive Baseline** | **Naive model won** (copying yesterday's price beat ML on daily data). | **ML beats Naive for BOTH crops:** Ridge cuts Tomato error by **15.84%**, and Random Forest + Weather achieves the lowest error on Onion. | Proves that multi-year weekly Machine Learning adds genuine forecasting value. |
| **Dashboard Design** | 5 tabs, including technical testing and econometric regression tables. | **4 clear academic tabs:** Volatility Overview, Weather Shocks & Lag Analysis, Retail Inflation, and 2025 ML Forecast Comparison. | Every table and visual directly supports the core research questions. |

### 30-Second Spoken Summary of the Upgrade
> *"In our first draft, we used only 1 year of daily data and tested on 3 dry winter months using complex regressions. Because daily temperatures barely change from one day to the next and 1 year was too small for Machine Learning, the simple Naive baseline ended up winning.*
>
> *To fix both limitations, we expanded to **10 years of weekly data (2016–2025)**—training on 9 years and testing across all available months of 2025—and replaced complex regressions with **Lagged Spearman Correlations** and **Shock-vs-Normal Week comparisons**.*
>
> *This completely solved the problem: heat shocks clearly reduce Tomato arrivals and raise prices **4 weeks later by 19.7%**, excess rain raises Onion prices within **0–2 weeks**, and our Machine Learning models now **beat the Naive baseline on both crops in 2025**."*

---

## 3. Methodology (Step by Step)

### Step 1: Multi-Year Data Collection (2016–2025)
We gathered real historical data from three official sources without fabricating missing records:
1. **Wholesale Mandi Markets (CEDA Agmarknet):** Daily Karnataka modal prices and arrival quantities for Tomato (3,548 price days) and Onion (3,396 price days) from January 2016 through October 30, 2025 (where official reporting ends; November–December 2025 and missing June–July 2024 arrival gaps were kept blank rather than invented).
2. **Statewide Weather (Open-Meteo Archive):** Daily rainfall, maximum temperature, and minimum temperature (3,653 days across 2016–2025) averaged across 8 major Karnataka agricultural and mandi hubs: Bengaluru, Kolar, Mysuru, Hubballi-Dharwad, Davangere, Shivamogga, Belagavi, and Kalaburagi.
3. **Retail Consumer Inflation (MoSPI Item-Level CPI):** Official monthly Consumer Price Index (Base 2012 = 100) specifically for Tomato and Onion from January 2016 to December 2025 (120 months total, 117 published months per item).

### Step 2: Weekly Aggregation & Zero-Leakage Design
- Daily data was grouped into **Monday–Sunday weeks**, producing **514 weekly observations per crop**.
- **Strict Chronological Split:**
  - **Training Window (2016–2024):** 470 weeks per crop used to learn weather norms, seasonal averages, and ML patterns.
  - **Out-of-Sample Testing Window (2025 Jan–Oct):** 44 weeks kept completely unseen during training.
- **Zero Future Leakage:** Normal weekly rainfall and temperature baselines (used to measure whether a week was unusually rainy or hot) and weekly seasonal price averages were calculated **strictly from 2016–2024 data only**.

### Step 3: Simple Statistical Tests (Explained Plainly)

#### A. Lagged Spearman Rank Correlation (0–8 Weeks)
- **What it does:** Checks whether unusually hot or rainy weeks tend to be followed by **higher prices or lower mandi arrivals** `0, 1, 2, 3, 4, 6, or 8` weeks later. It gives a score between **−1 and +1** (positive means both move up together; negative means one goes up while the other drops).
- **Why "Rank" correlation?** Vegetable prices sometimes jump violently (for example, Tomato crossing ₹7,000/quintal). Regular correlation gets distorted by extreme spikes and assumes a straight line. Spearman compares **rankings** from lowest week to highest week, so extreme spikes do not break the calculation.
- **Why lags of 0–8 weeks?** Weather does not harm crops overnight. Testing up to 8 weeks reveals **exactly how long** a heat wave or rainstorm takes to show up in wholesale mandi prices.

#### B. Weather Shock vs. Normal Weeks (Mann–Whitney U Test)
- **What it does:** Splits all weeks over the 10-year period into two groups:
  1. **Weather Shock Weeks:** Weeks where rainfall or maximum temperature was more than **1 standard deviation above normal** (`z > 1`) for that week of the year.
  2. **Normal Weeks:** All other regular weeks.
  We then compare actual market prices **2 weeks and 4 weeks later** between Shock Weeks and Normal Weeks.
- **What the Mann–Whitney U Test checks:** It tests whether the price jump after a weather shock is a **real pattern** or just **random luck** ($p < 0.05$ means statistically real), without requiring prices to follow a normal bell curve.

> **One-Sentence Viva Answer:**  
> *"Because vegetable prices have sudden extreme spikes and don't follow a simple straight line or bell curve, we used **Lagged Spearman correlation** to measure how many weeks later weather affects arrivals and prices, and the **Mann–Whitney U test** to prove whether prices after extreme weather weeks are genuinely higher than after normal weeks."*

### Step 4: Machine Learning Forecasting Models (Model A vs. Model B)
We evaluated **4 forecasting approaches** on the 44 unseen weeks of 2025:

| Model | How It Works (Simple English) | Why We Included It |
| :--- | :--- | :--- |
| **Naive (Last Week)** | Simply guesses that next week's price equals this week's price. | **Benchmark to beat.** Any useful ML model must outperform this zero-effort rule. |
| **Ridge Regression** | A regularized linear equation that balances all past prices and weather trends smoothly without letting any single variable dominate. | Best when trends are smooth and predictors (like past weekly prices) move closely together. |
| **Random Forest** | Combines 300 independent decision trees and averages their predictions. | Captures sudden non-linear jumps—for instance, prices spiking only when rainfall or heat crosses a critical stress threshold. |
| **XGBoost** | Builds decision trees one after another, where each new tree specifically fixes the errors made by earlier trees. | Strong at picking up subtle interactions between market arrivals, seasonality, and lagged weather shocks. |

Each ML model was trained and tested in **two setups**:
- **Model A (No Weather):** Uses only past weekly prices (1–8 week lags), 4-week and 8-week moving averages and volatility, past mandi arrivals, and 2016–2024 seasonal weekly averages.
- **Model B (+ Weather):** Uses everything in Model A **plus** 1–4 week lagged rainfall anomalies, temperature anomalies, rainy-day counts, and shock flags.

---

## 4. Analysis and Outcomes

### A. 10-Year Volatility Comparison (2016–2025 Weekly)

| Metric | Tomato | Onion |
| :--- | :---: | :---: |
| **Mean Wholesale Modal Price** | ₹1,471.64 / qtl | ₹1,703.98 / qtl |
| **Price Range (Min – Max)** | ₹350.58 – ₹7,483.12 | ₹633.91 – ₹6,793.10 |
| **Overall Volatility (Coefficient of Variation)** | **70.9%** | **53.8%** |
| **Mean 4-Week Rolling Volatility** | **15.93%** | **8.15%** |
| **Mean MoSPI Retail CPI (Base 2012 = 100)** | 173.91 (avg 12.94% YoY) | 220.37 (avg 11.57% YoY) |

### B. Weather Shock & Lead-Lag Outcomes
- **Tomato is driven by Heat Stress (Delayed Supply Shock):**
  - Higher-than-normal maximum temperatures significantly reduce Tomato mandi arrivals **2 to 8 weeks later** ($\rho = -0.103, p = 0.021$ at 2 weeks, strengthening steadily to $\rho = -0.202, p < 0.0001$ at 8 weeks).
  - As supply tightens, Tomato wholesale prices rise **3 to 8 weeks later** ($\rho = +0.087, p = 0.049$ at 3 weeks, rising to $\rho = +0.208, p < 0.0001$ at 8 weeks).
  - Comparing extreme weeks directly: **4 weeks after a Heat Stress week**, Tomato averages **₹1,680.07/qtl** versus **₹1,403.56/qtl** after normal weeks—a **+19.70% higher price** (Mann–Whitney $p = 0.0473$, statistically significant).
- **Onion is driven by Excess Rainfall (Immediate Logistics & Storage Shock):**
  - Above-normal rainfall significantly pushes Onion prices higher within **0 to 2 weeks** ($\rho = +0.123, p = 0.0056$ in the same week; $\rho = +0.118, p = 0.0077$ at 1 week; $\rho = +0.097, p = 0.0297$ at 2 weeks).

### C. 2025 Out-of-Sample Weekly Forecast Results (44 Test Weeks)

| Commodity | Model & Setup | RMSE (₹/qtl) | MAPE (%) | $R^2$ | vs. Naive Baseline |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Tomato** | Naive (Last Week) | 185.45 | 9.36% | 0.8418 | Baseline |
| **Tomato** | **Ridge — Model A (No Weather)** *(Best)* | **156.07** | **8.46%** | **0.8880** | **−15.84% lower error** |
| **Tomato** | Random Forest — Model B (+ Weather) | 193.06 | 11.28% | 0.8286 | +4.10% higher error |
| **Onion** | Naive (Last Week) | 218.45 | 7.84% | 0.7930 | Baseline |
| **Onion** | Random Forest — Model A (No Weather) | 218.41 | 7.74% | 0.7931 | −0.02% lower error |
| **Onion** | **Random Forest — Model B (+ Weather)** *(Best)* | **217.68** | **7.64%** | **0.7945** | **Beats Naive & Model A** |

---

## 5. Inference (Why the Market Behaves This Way)

1. **Perishability Controls Volatility:** Tomatoes spoil within days and cannot sit in warehouses, so any harvest disruption immediately creates sharp price spikes (nearly **2× higher** 4-week rolling volatility than Onion). Onions can be dried and stored for months, smoothing out routine shocks.
2. **Each Crop Has Its Own Weather Trigger:**
   - **Tomato** suffers most from **heat stress**, which damages flowering and crop yields in the field—shrinking mandi arrivals and raising prices **3 to 8 weeks later**.
   - **Onion** suffers most from **excess rainfall**, which damages cured bulbs and disrupts drying and transport—showing up in prices almost immediately (**0 to 2 weeks**).
3. **Why Weather Improved Onion Forecasts More Than Tomato Forecasts at a 1-Week Horizon:**
   - Because rain impacts Onion prices within `1–2` weeks, the `1–4` week weather lags in **Model B (Random Forest)** directly improved 1-week-ahead Onion accuracy over both Naive and Model A.
   - Because heat shocks hit Tomato prices **4–8 weeks later**, 1-week-ahead price changes are already largely reflected in recent price momentum and 9-year seasonal patterns (**Model A Ridge**), which still outperformed Naive by nearly **16%**.

---

## 6. Conclusion

- Moving from 1 year of daily data to a **10-year weekly framework (2016–2025)** gave our statistical tests and Machine Learning models enough historical depth to succeed:
  1. Weekly lead-lag correlations and shock comparisons clearly proved the real agricultural link between **heat stress → lower arrivals → higher Tomato prices (+19.7% at +4 weeks)** and **excess rain → higher Onion prices (0–2 weeks)**—all without needing complex econometric regressions.
  2. Multi-year Machine Learning models **beat the Naive baseline on both Tomato and Onion in 2025**, with weather features adding measurable accuracy for Onion.
- **Policy & Market Takeaway:** State agriculture boards, cold-chain operators, and price stabilization agencies should monitor **weekly temperature anomalies as a 4-to-8-week early warning signal for Tomato**, and **excess rainfall anomalies as an immediate 0-to-2-week alert for Onion**, instead of waiting until retail inflation surges.

---

## 7. Quick Viva Q&A Cheat Sheet

- **Q: Why compare Ridge, Random Forest, and XGBoost against Naive?**  
  *A: Naive checks if ML is actually learning anything useful. Ridge tests smooth linear momentum, Random Forest captures sudden threshold spikes, and XGBoost learns layered interactions.*
- **Q: Why did you remove OLS/HAC regressions?**  
  *A: Vegetable prices have extreme spikes and time lags that violate simple linear assumptions; Lagged Spearman Rank Correlation and the Mann–Whitney U test measure the exact same relationships without fragile assumptions and are much easier to interpret accurately.*
- **Q: How did you make sure 2025 test data didn't leak into training?**  
  *A: Weather normal baselines, seasonal price averages, feature scaling, and model fitting used **2016–2024 data strictly**, and every forecast feature used values lagged by at least 1 full week.*
