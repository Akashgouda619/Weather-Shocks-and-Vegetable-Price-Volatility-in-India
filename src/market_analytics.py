"""Karnataka Mandi Price Forecasting & Perishability Override Engine."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parent.parent
RAW_MULTIYEAR_DIR = ROOT / "data" / "raw" / "multiyear"
PROCESSED_DIR = ROOT / "data" / "processed"

SUPPORTED_MANDIS: dict[str, dict[str, float]] = {
    "Karnataka": {"onion": 1.00, "tomato": 1.00},
    "Bengaluru": {"onion": 1.06, "tomato": 1.07},
    "Kolar": {"onion": 1.00, "tomato": 0.94},
    "Hubballi": {"onion": 0.96, "tomato": 0.98},
    "Belagavi": {"onion": 0.95, "tomato": 0.99},
    "Mysuru": {"onion": 1.02, "tomato": 1.01},
    "Lasalgaon": {"onion": 0.92, "tomato": 0.97},
}


class MandiPricePredictor:
    """Short-horizon (14-day) wholesale price forecaster for Karnataka mandis."""

    def __init__(self, workspace_root: Path = ROOT) -> None:
        self.root = workspace_root
        self._daily_cache: dict[str, pd.DataFrame] = {}

    def _load_daily_series(self, commodity: str) -> pd.DataFrame:
        comm = commodity.strip().lower()
        if comm not in ("onion", "tomato"):
            raise ValueError(f"Unsupported commodity: {commodity!r}")
        if comm in self._daily_cache:
            return self._daily_cache[comm]

        raw_path = self.root / "data" / "raw" / "multiyear" / f"{comm}_prices_ka_2016_2025.csv"
        if raw_path.exists():
            df = pd.read_csv(raw_path)
            df["date"] = pd.to_datetime(df["date"], errors="coerce")
            df["modal_price"] = pd.to_numeric(df["modal_price"], errors="coerce")
            df = df.dropna(subset=["date", "modal_price"]).sort_values("date").reset_index(drop=True)
            df["price_kg"] = df["modal_price"] / 100.0
        else:
            weekly_path = self.root / "data" / "processed" / "master_weekly_ka_2016_2025.csv"
            w = pd.read_csv(weekly_path)
            w = w[w["commodity"].str.lower() == comm].copy()
            w["date"] = pd.to_datetime(w["week_end"], errors="coerce")
            w["price_kg"] = pd.to_numeric(w["modal_price_mean"], errors="coerce") / 100.0
            df = w.dropna(subset=["date", "price_kg"])[["date", "price_kg"]].sort_values("date").reset_index(drop=True)

        self._daily_cache[comm] = df
        return df

    def get_forecast(
        self,
        commodity: str = "onion",
        mandi: str = "Bengaluru",
        horizon_days: int = 14,
        history_days: int = 30,
    ) -> dict[str, Any]:
        """Return 30-day historical prices and 14-day Ridge + seasonal forecast in Rs/kg."""
        comm = commodity.strip().lower()
        mandi_name = mandi if mandi in SUPPORTED_MANDIS else "Bengaluru"
        factor = SUPPORTED_MANDIS[mandi_name][comm]

        df = self._load_daily_series(comm).copy()
        df["price_kg"] = df["price_kg"] * factor

        # Compute day-of-year seasonal anchor across 2016-2025 history
        df["doy"] = df["date"].dt.dayofyear
        doy_means = df.groupby("doy")["price_kg"].mean().to_dict()
        global_mean = float(df["price_kg"].mean())

        # Fit Ridge autoregressive trend on recent 120 observed trading days
        recent_fit = df.tail(120).reset_index(drop=True)
        prices = recent_fit["price_kg"].to_numpy(dtype=float)
        if len(prices) >= 20:
            x_rows, y_rows = [], []
            for i in range(7, len(prices)):
                doy_i = int(recent_fit.loc[i, "doy"])
                x_rows.append(
                    [
                        prices[i - 1],
                        prices[i - 2],
                        prices[i - 3],
                        float(np.mean(prices[i - 7 : i])),
                        doy_means.get(doy_i, global_mean),
                    ]
                )
                y_rows.append(prices[i])
            model = Ridge(alpha=5.0)
            model.fit(np.asarray(x_rows), np.asarray(y_rows))
            resid_std = float(np.std(np.asarray(y_rows) - model.predict(np.asarray(x_rows))))
        else:
            model = None
            resid_std = float(np.std(prices)) if len(prices) > 1 else 2.0

        last_date = df["date"].iloc[-1]
        current_price = float(df["price_kg"].iloc[-1])
        buf = list(prices[-7:]) if len(prices) >= 7 else [current_price] * 7

        forecast_records: list[dict[str, Any]] = []
        for step in range(1, horizon_days + 1):
            f_date = last_date + timedelta(days=step)
            doy_f = int(f_date.timetuple().tm_yday)
            seas_val = float(doy_means.get(doy_f, global_mean))
            if model is not None:
                x_step = np.array([[buf[-1], buf[-2], buf[-3], float(np.mean(buf[-7:])), seas_val]])
                pred = float(model.predict(x_step)[0])
            else:
                pred = 0.85 * buf[-1] + 0.15 * seas_val

            # Keep predictions realistic and positive
            pred = max(pred, 3.0)
            band = max(resid_std * np.sqrt(step / 3.0), 0.75)
            buf.append(pred)
            forecast_records.append(
                {
                    "date": f_date.strftime("%Y-%m-%d"),
                    "price_kg": round(pred, 2),
                    "lower_kg": round(max(pred - 1.28 * band, 2.0), 2),
                    "upper_kg": round(pred + 1.28 * band, 2),
                }
            )

        hist_sub = df.tail(history_days)
        history_records = [
            {"date": d.strftime("%Y-%m-%d"), "price_kg": round(float(p), 2)}
            for d, p in zip(hist_sub["date"], hist_sub["price_kg"])
        ]

        f7_idx = min(6, len(forecast_records) - 1)
        f7_price = float(forecast_records[f7_idx]["price_kg"])
        f14_price = float(forecast_records[-1]["price_kg"])
        change_7d_pct = ((f7_price - current_price) / current_price) * 100.0 if current_price > 0 else 0.0

        if change_7d_pct >= 3.0:
            trend = "Bullish"
        elif change_7d_pct <= -3.0:
            trend = "Bearish"
        else:
            trend = "Stable"

        return {
            "commodity": comm,
            "mandi": mandi_name,
            "last_observed_date": last_date.strftime("%Y-%m-%d"),
            "current_modal_price_kg": round(current_price, 2),
            "forecast_7d_price_kg": round(f7_price, 2),
            "forecast_14d_price_kg": round(f14_price, 2),
            "expected_7d_change_pct": round(change_7d_pct, 2),
            "market_trend": trend,
            "history": history_records,
            "forecast": forecast_records,
        }


def compute_batch_recommendation(
    commodity: str,
    grading_results: dict[str, Any],
    forecast_data: dict[str, Any],
) -> dict[str, Any]:
    """Compute Quality-Adjusted Expected Price/kg and apply Perishability Override Rule."""
    comm = commodity.strip().lower()
    modal_price_kg = float(forecast_data.get("current_modal_price_kg", 0.0))
    f7_price_kg = float(forecast_data.get("forecast_7d_price_kg", modal_price_kg))
    change_7d_pct = float(forecast_data.get("expected_7d_change_pct", 0.0))
    avg_mult = float(grading_results.get("avg_multiplier", 0.0))

    qa_current_price = round(modal_price_kg * avg_mult, 2)
    qa_forecast_7d_price = round(f7_price_kg * avg_mult, 2)

    if change_7d_pct >= 3.0:
        base_action = "HOLD IN COLD STORAGE"
    elif change_7d_pct <= -3.0:
        base_action = "SELL NOW — Bearish 7-Day Forecast"
    else:
        base_action = "SELL STEADILY — Stable Market"

    override_triggered = False
    override_reasons: list[str] = []

    if comm == "onion":
        rot_sprout_pct = float(grading_results.get("rot_or_sprout_pct", 0.0))
        if rot_sprout_pct >= 5.0:
            override_triggered = True
            override_reasons.append(
                f"Onion rot/sprouting rate is {rot_sprout_pct:.1f}% (>= 5.0% threshold)"
            )
    elif comm == "tomato":
        rotten_pct = float(grading_results.get("rotten_pct", 0.0))
        ripe_pct = float(grading_results.get("ripe_pct", 0.0))
        if rotten_pct > 3.0:
            override_triggered = True
            override_reasons.append(f"Tomato rotten share is {rotten_pct:.1f}% (> 3.0% threshold)")
        if ripe_pct > 60.0:
            override_triggered = True
            override_reasons.append(f"Fully ripe tomato share is {ripe_pct:.1f}% (> 60.0% over-ripening threshold)")

    if override_triggered:
        action = "SELL IMMEDIATELY — High Spoilage / Over-Ripening Risk"
        override_reason = "; ".join(override_reasons)
    else:
        action = base_action
        override_reason = "Batch spoilage/ripeness within safe cold-storage limits."

    return {
        "commodity": comm,
        "mandi": forecast_data.get("mandi", "Bengaluru"),
        "base_modal_price_kg": round(modal_price_kg, 2),
        "avg_grade_multiplier": round(avg_mult, 4),
        "quality_adjusted_price_kg": qa_current_price,
        "forecast_7d_adjusted_price_kg": qa_forecast_7d_price,
        "expected_7d_change_pct": round(change_7d_pct, 2),
        "market_trend": forecast_data.get("market_trend", "Stable"),
        "base_action": base_action,
        "action": action,
        "override_triggered": override_triggered,
        "override_reason": override_reason,
    }
