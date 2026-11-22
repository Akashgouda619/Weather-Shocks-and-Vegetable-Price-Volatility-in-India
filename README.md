# Weather Shocks and Vegetable Price Volatility in India (Karnataka, FY 2024–25)

**RVCE V Semester PoME (Principles of Management and Economics) Project**

An empirical analysis comparing wholesale price volatility, weather anomaly associations, consumer inflation (Base `2012=100`), and out-of-sample forecasting for **Tomato** (perishable) vs. **Onion** (semi-storable) in **Karnataka** across **FY 2024–25 (`2024-04-01` to `2025-03-31`)**.

## Data Sources & Integrity Notes
- **Wholesale Prices & Arrivals (CEDA Agmarknet API v1):** Daily Karnataka wholesale prices (`min_price`, `max_price`, `modal_price`) and arrival quantities (`quantity`). Note: CEDA returned `No data exists` for Karnataka arrival quantities in `2024-06` and `2024-07`; those gaps are preserved strictly as `NaN` (never invented or imputed).
- **Daily Historical Weather (Open-Meteo Archive API):** Daily `precipitation_sum`, `temperature_2m_max`, and `temperature_2m_min` (`timezone=Asia/Kolkata`) across 8 Karnataka hubs (`Bengaluru`, `Kolar`, `Mysuru`, `Davangere`, `Shivamogga`, `Hubballi-Dharwad`, `Belagavi`, `Kalaburagi`), aggregated to a state daily mean. Weather anomalies use a strictly backward-looking trailing 30-day baseline (`anomaly[t] = value[t] - mean(value[t-30 : t-1])`).
- **Monthly Consumer Price Index (MoSPI e-Sankhyiki API, Base `2012=100`):** Consistent Base `2012=100` monthly indices (`2024-04` to `2025-03`) including item-level **Tomato** and **Onion** CPI (`getItemIndex`) as well as All-India and state-level indices (`getCPIIndex`).
- **Statistical Scope:** OLS / Newey-West HAC (`maxlags=7`) regressions report **observational statistical associations only — not causal proof**.

## Project Structure
```text
├── app.py                          # Clean academic Streamlit dashboard
├── requirements.txt                # Python dependencies
├── scripts/
│   ├── download_datasets.py        # CEDA Agmarknet & Open-Meteo raw downloader (requires CEDA_API_KEY in .env)
│   ├── fetch_weather_data.py       # Open-Meteo 8-hub & state daily weather fetcher
│   └── fetch_cpi_data.py           # MoSPI Base 2012=100 CPI & item-level Tomato/Onion fetcher
├── src/
│   ├── build_master.py             # Builds master_daily_ka_2024_25.csv & master_monthly_ka_2024_25.csv
│   └── analyze_and_forecast.py     # EDA, OLS/HAC regressions, plots & chronological Model A vs B evaluation
├── tests/
│   └── test_pipeline.py            # 4 pytest checkpoints (raw integrity, zero leakage, math, finite metrics)
├── data/
│   ├── raw/                        # Raw CEDA, Open-Meteo & MoSPI datasets
│   └── processed/                  # Cleaned master daily (730 rows) & monthly (24 rows) datasets
└── outputs/
    ├── plots/                      # Academic PNG charts
    ├── eda_commodity_comparison.csv
    ├── regression_results.csv
    ├── forecast_metrics.csv
    └── forecast_predictions.csv
```

## Setup & Usage
### Quick Launch (Windows)
Double-click `run_app.bat` (or run `run_app.bat` from Command Prompt / PowerShell) to automatically install dependencies from `requirements.txt`, ensure processed datasets/outputs exist, and launch the Streamlit dashboard.

### Manual Commands
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. *(Optional — only needed to re-download CEDA raw data)* Create a `.env` file (excluded from Git) containing:
   ```text
   CEDA_API_KEY=<your_api_key>
   ```
3. Build master datasets & run statistical/forecasting evaluation:
   ```bash
   python src/build_master.py
   python src/analyze_and_forecast.py
   ```
4. Run automated checkpoint tests:
   ```bash
   python -m pytest -v tests/test_pipeline.py --junitxml=outputs/pytest_junit.xml
   ```
5. Launch the local Streamlit dashboard:
   ```bash
   python -m streamlit run app.py
   ```

