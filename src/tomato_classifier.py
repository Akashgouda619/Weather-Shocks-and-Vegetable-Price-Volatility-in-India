"""Commercial Tomato ripeness, rot, and size grading module."""

from __future__ import annotations

from typing import Any

TOMATO_GRADE_MULTIPLIERS = {
    "Grade A": 1.00,
    "Grade B": 0.70,
    "Grade C": 0.45,
    "Grade D": 0.00,
}


def normalize_ripeness_label(raw_label: str | None) -> str:
    """Normalize Stage-2 classifier label into {unripe, half_ripe, ripe, rotten}."""
    if not raw_label:
        return "ripe"
    key = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("raw", "unripe", "green"):
        return "unripe"
    if key in ("half_ripe", "halfripe", "semi_ripe", "turning"):
        return "half_ripe"
    if key in ("rotten", "rot", "spoiled", "damaged"):
        return "rotten"
    return "ripe"


def grade_tomato(det: dict[str, Any]) -> dict[str, Any]:
    """Grade one detected tomato into commercial tiers (Grade A-D).

    Rules:
    - Grade D (Reject, 0%): ``rotten``
    - Grade C (45%): undersized (diameter < 35 mm)
    - Grade A (100%): ``ripe`` or ``half_ripe`` with diameter >= 50 mm
    - Grade B (70%): ``ripe`` / ``half_ripe`` (35-50 mm) or mature ``unripe`` (>= 35 mm)
    """
    diameter_mm = float(det.get("max_diameter", 0.0))
    ripeness = normalize_ripeness_label(det.get("model_class"))

    if ripeness == "rotten":
        grade = "Grade D"
        tier_note = "Rotten — Reject / Processing Only"
    elif diameter_mm < 35.0:
        grade = "Grade C"
        tier_note = f"Undersized ({diameter_mm:.1f} mm < 35 mm)"
    elif ripeness in ("ripe", "half_ripe") and diameter_mm >= 50.0:
        grade = "Grade A"
        tier_note = f"Export/Premium ({ripeness}, {diameter_mm:.1f} mm)"
    else:
        grade = "Grade B"
        tier_note = (
            f"Mature unripe ({diameter_mm:.1f} mm)"
            if ripeness == "unripe"
            else f"Standard market size ({ripeness}, {diameter_mm:.1f} mm)"
        )

    return {
        **det,
        "commodity": "tomato",
        "ripeness_class": ripeness,
        "tier_note": tier_note,
        "grade": grade,
        "price_multiplier": TOMATO_GRADE_MULTIPLIERS[grade],
    }


def grade_tomato_batch(detections: list[dict[str, Any]]) -> dict[str, Any]:
    """Grade a batch of detected tomatoes and compute ripeness & rot percentages."""
    items = [grade_tomato(d) for d in detections]
    grade_counts = {"Grade A": 0, "Grade B": 0, "Grade C": 0, "Grade D": 0}
    ripeness_counts = {"unripe": 0, "half_ripe": 0, "ripe": 0, "rotten": 0}

    for it in items:
        grade_counts[it["grade"]] = grade_counts.get(it["grade"], 0) + 1
        ripeness_counts[it["ripeness_class"]] = ripeness_counts.get(it["ripeness_class"], 0) + 1

    n = len(items)
    if n == 0:
        return {
            "commodity": "tomato",
            "total_items": 0,
            "items": [],
            "grade_counts": grade_counts,
            "ripeness_counts": ripeness_counts,
            "avg_multiplier": 0.0,
            "rotten_pct": 0.0,
            "ripe_pct": 0.0,
            "avg_diameter_mm": 0.0,
            "summary_grade": "N/A",
        }

    avg_mult = sum(it["price_multiplier"] for it in items) / n
    rotten_pct = (ripeness_counts["rotten"] / n) * 100.0
    ripe_pct = (ripeness_counts["ripe"] / n) * 100.0
    avg_diam = sum(float(it["max_diameter"]) for it in items) / n
    dominant_grade = max(grade_counts.items(), key=lambda kv: kv[1])[0]

    return {
        "commodity": "tomato",
        "total_items": n,
        "items": items,
        "grade_counts": grade_counts,
        "ripeness_counts": ripeness_counts,
        "avg_multiplier": round(avg_mult, 4),
        "rotten_pct": round(rotten_pct, 2),
        "ripe_pct": round(ripe_pct, 2),
        "avg_diameter_mm": round(avg_diam, 2),
        "summary_grade": dominant_grade,
    }
