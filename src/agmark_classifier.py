"""AGMARK Onion quality grading combining Roboflow classes, diameter, and HSV checks."""

from __future__ import annotations

from typing import Any

GRADE_ORDER = {"Grade A": 0, "Grade B": 1, "Grade C": 2, "Grade D": 3}
GRADE_MULTIPLIERS = {
    "Grade A": 1.00,
    "Grade B": 0.80,
    "Grade C": 0.55,
    "Grade D": 0.00,
}

ROBOFLOW_CLASS_MAP = {
    "extra class": "Grade A",
    "extra_class": "Grade A",
    "class 1": "Grade B",
    "class_1": "Grade B",
    "class 2": "Grade C",
    "class_2": "Grade C",
    "reject": "Grade D",
}


def _worst_grade(*grades: str) -> str:
    valid = [g for g in grades if g in GRADE_ORDER]
    if not valid:
        return "Grade C"
    return max(valid, key=lambda g: GRADE_ORDER[g])


def grade_by_diameter_mm(diameter_mm: float) -> str:
    """AGMARK onion bulb diameter tiers."""
    if diameter_mm >= 55.0:
        return "Grade A"
    if diameter_mm >= 40.0:
        return "Grade B"
    if diameter_mm >= 30.0:
        return "Grade C"
    return "Grade D"


def grade_by_model_class(model_class: str | None) -> str | None:
    if not model_class:
        return None
    key = model_class.strip().lower()
    return ROBOFLOW_CLASS_MAP.get(key)


def grade_by_hsv_defects(hsv_metrics: dict[str, float] | None) -> tuple[str, bool, str]:
    """Check HSV rot/black-mold and green-sprout ratios on the onion ROI."""
    if not hsv_metrics:
        return "Grade A", False, "No visual defect"
    rot_pct = float(hsv_metrics.get("rot_pct", 0.0))
    sprout_pct = float(hsv_metrics.get("sprout_pct", 0.0))
    if rot_pct >= 8.0 or sprout_pct >= 6.0:
        reason = "Rot detected" if rot_pct >= 8.0 else "Sprouting detected"
        return "Grade D", True, f"{reason} (rot={rot_pct:.1f}%, sprout={sprout_pct:.1f}%)"
    if rot_pct >= 4.0 or sprout_pct >= 3.0:
        return "Grade C", True, f"Mild blemish/sprout (rot={rot_pct:.1f}%, sprout={sprout_pct:.1f}%)"
    return "Grade A", False, "Clean surface"


def grade_onion(det: dict[str, Any]) -> dict[str, Any]:
    """Grade one detected onion using the conservative worst-grade rule."""
    diameter_mm = float(det.get("max_diameter", 0.0))
    model_class = str(det.get("model_class") or "")
    hsv_metrics = det.get("hsv_metrics") or {}

    diam_grade = grade_by_diameter_mm(diameter_mm)
    model_grade = grade_by_model_class(model_class)
    hsv_grade, hsv_defect, hsv_note = grade_by_hsv_defects(hsv_metrics)

    candidates = [diam_grade, hsv_grade]
    if model_grade is not None:
        candidates.append(model_grade)
    final_grade = _worst_grade(*candidates)

    is_rot_or_sprout = bool(hsv_defect or (model_grade == "Grade D"))
    return {
        **det,
        "commodity": "onion",
        "diameter_grade": diam_grade,
        "model_grade": model_grade or "N/A",
        "hsv_grade": hsv_grade,
        "hsv_note": hsv_note,
        "is_rot_or_sprout": is_rot_or_sprout,
        "grade": final_grade,
        "price_multiplier": GRADE_MULTIPLIERS[final_grade],
    }


def grade_onion_batch(detections: list[dict[str, Any]]) -> dict[str, Any]:
    """Grade a batch of detected onions and compute batch quality summary metrics."""
    items = [grade_onion(d) for d in detections]
    counts = {"Grade A": 0, "Grade B": 0, "Grade C": 0, "Grade D": 0}
    for it in items:
        counts[it["grade"]] = counts.get(it["grade"], 0) + 1

    n = len(items)
    if n == 0:
        return {
            "commodity": "onion",
            "total_items": 0,
            "items": [],
            "grade_counts": counts,
            "avg_multiplier": 0.0,
            "rot_or_sprout_pct": 0.0,
            "avg_diameter_mm": 0.0,
            "summary_grade": "N/A",
        }

    avg_mult = sum(it["price_multiplier"] for it in items) / n
    rot_sprout_n = sum(1 for it in items if it["is_rot_or_sprout"])
    rot_sprout_pct = (rot_sprout_n / n) * 100.0
    avg_diam = sum(float(it["max_diameter"]) for it in items) / n
    dominant_grade = max(counts.items(), key=lambda kv: (kv[1], -GRADE_ORDER[kv[0]]))[0]

    return {
        "commodity": "onion",
        "total_items": n,
        "items": items,
        "grade_counts": counts,
        "avg_multiplier": round(avg_mult, 4),
        "rot_or_sprout_pct": round(rot_sprout_pct, 2),
        "avg_diameter_mm": round(avg_diam, 2),
        "summary_grade": dominant_grade,
    }
