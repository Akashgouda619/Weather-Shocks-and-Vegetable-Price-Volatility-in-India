@echo off
setlocal
cd /d "%~dp0"

echo Checking Python installation...
python --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python is not installed or not on PATH. Please install Python 3.10+ first.
    pause
    exit /b 1
)

echo Installing required Python packages from requirements.txt...
python -m pip install -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Failed to install dependencies from requirements.txt.
    pause
    exit /b 1
)

if not exist "data\processed\master_weekly_ka_2016_2025.csv" (
    echo Building processed master datasets...
    python src\build_master.py
    if errorlevel 1 (
        echo [ERROR] Failed to build master datasets.
        pause
        exit /b 1
    )
)

if not exist "outputs\forecast_metrics.csv" (
    echo Running analysis and forecasting evaluation...
    python src\analyze_and_forecast.py
    if errorlevel 1 (
        echo [ERROR] Failed to run analysis and forecasting.
        pause
        exit /b 1
    )
)

echo Starting Streamlit dashboard on http://localhost:8501 ...
python -m streamlit run app.py --browser.gatherUsageStats false
if errorlevel 1 (
    echo [ERROR] Streamlit exited with an error.
    pause
    exit /b 1
)

endlocal

