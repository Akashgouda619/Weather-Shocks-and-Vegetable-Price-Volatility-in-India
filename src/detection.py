"""Dual-commodity (Onion & Tomato) computer vision detection and measurement module.

- Onion pipeline (commodity="onion"):
  Tier 1: Roboflow Hosted Instance Segmentation (onion-grading/7)
  Tier 2: Local YOLO weights in models/onion/ (if present)
  Tier 3: OpenCV watershed + contour segmentation (offline fallback)
- Tomato pipeline (commodity="tomato"):
  Stage 1: Local YOLO26s detector (models/tomato/weights/detector_yolo26s_best.pt, 640px)
  Stage 2: 10%-padded crop resized to 160x160 -> local YOLO26s-cls ripeness classifier
           (models/tomato/weights/ripeness_yolo26s-cls_best.pt)
"""

from __future__ import annotations

import base64
import json
import math
import os
from pathlib import Path
from typing import Any

import cv2
from dotenv import load_dotenv
import numpy as np
import requests

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
TOMATO_WEIGHTS_DIR = MODELS_DIR / "tomato" / "weights"
ONION_MODELS_DIR = MODELS_DIR / "onion"

load_dotenv(ROOT / ".env", override=False)

_YOLO_CACHE: dict[str, Any] = {}
_IMAGENET_CACHE: dict[str, Any] = {}

NON_PRODUCE_IMAGENET = {
    "banana", "orange", "lemon", "pineapple", "strawberry", "custard apple",
    "jackfruit", "fig", "broccoli", "cauliflower", "cucumber", "zucchini",
    "spaghetti squash", "acorn squash", "butternut squash", "corn", "mushroom",
    "agaric", "bolete", "chestnut", "acorn", "buckeye", "coconut", "artichoke",
    "cardoon", "daisy", "sunflower",
}
OTHER_OBJECTS_IMAGENET = {
    "laptop", "notebook", "cellular telephone", "computer keyboard", "monitor",
    "television", "sports car", "minivan", "golden retriever", "labrador retriever",
    "tabby", "persian cat", "sunglasses",
}


def _get_imagenet_predictions(image_bgr: np.ndarray, topk: int = 3) -> list[tuple[str, float]]:
    """Run cached pre-trained MobileNetV3-Large ImageNet classifier (local weights)."""
    try:
        import torch
        import torchvision.models as tv_models
        from PIL import Image

        if "model" not in _IMAGENET_CACHE:
            weights = tv_models.MobileNet_V3_Large_Weights.DEFAULT
            model = tv_models.mobilenet_v3_large(weights=weights).eval()
            _IMAGENET_CACHE["model"] = model
            _IMAGENET_CACHE["tf"] = weights.transforms()
            _IMAGENET_CACHE["cats"] = weights.meta["categories"]

        rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        x = _IMAGENET_CACHE["tf"](pil_img).unsqueeze(0)
        with torch.no_grad():
            probs = torch.softmax(_IMAGENET_CACHE["model"](x)[0], dim=0)
            vals, idxs = torch.topk(probs, k=topk)
        cats = _IMAGENET_CACHE["cats"]
        return [(str(cats[int(i)]).lower(), float(v.item())) for v, i in zip(vals, idxs)]
    except Exception:
        return []


def _crop_color_profile(image_bgr: np.ndarray, contour: np.ndarray | None = None) -> dict[str, float]:
    """Compute key HSV color percentages for chikoo/citrus/green/onion-skin validation."""
    h, w = image_bgr.shape[:2]
    if contour is not None and len(contour) >= 3:
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(mask, [np.asarray(contour, dtype=np.int32)], -1, 255, thickness=-1)
        in_mask = mask > 0
    else:
        in_mask = np.ones((h, w), dtype=bool)

    total = int(np.count_nonzero(in_mask))
    if total == 0:
        return {"brown_pct": 0.0, "green_pct": 0.0, "citrus_pct": 0.0, "onion_skin_pct": 0.0}

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h_ch = hsv[:, :, 0][in_mask]
    s_ch = hsv[:, :, 1][in_mask]
    v_ch = hsv[:, :, 2][in_mask]

    # Dull earthy/sandy brown (chikoo / sapota / potato)
    brown = (h_ch >= 10) & (h_ch <= 25) & (s_ch >= 45) & (s_ch <= 155) & (v_ch >= 50) & (v_ch <= 185)
    # Distinct green fruit/vegetable
    green = (h_ch >= 32) & (h_ch <= 88) & (s_ch >= 45) & (v_ch >= 40)
    # Bright citrus yellow/orange
    citrus = (h_ch >= 18) & (h_ch <= 34) & (s_ch >= 145) & (v_ch >= 110)
    # Indian red/purple/pink onion skin or papery cream-white bulb
    onion_skin = (
        ((h_ch >= 142) | (h_ch <= 10)) & (s_ch >= 30) & (v_ch >= 45)
    ) | ((s_ch <= 60) & (v_ch >= 135))

    return {
        "brown_pct": round((float(np.count_nonzero(brown)) / total) * 100.0, 1),
        "green_pct": round((float(np.count_nonzero(green)) / total) * 100.0, 1),
        "citrus_pct": round((float(np.count_nonzero(citrus)) / total) * 100.0, 1),
        "onion_skin_pct": round((float(np.count_nonzero(onion_skin)) / total) * 100.0, 1),
    }


def validate_commodity_image(
    image_bgr: np.ndarray,
    commodity: str,
    detections: list[dict[str, Any]],
    backend: str = "",
) -> dict[str, Any]:
    """Verify the uploaded image actually matches the selected commodity (tomato or onion)."""
    comm = commodity.strip().lower()
    inet_preds = _get_imagenet_predictions(image_bgr, topk=3)

    # 1. ImageNet strong non-target fruit/vegetable/object rejection
    for label, prob in inet_preds:
        if label in NON_PRODUCE_IMAGENET and prob >= 0.25:
            return {
                "is_valid": False,
                "reason": "other_fruit_or_veg",
                "detected_other": label,
                "message": f"This image is not {'an Onion' if comm == 'onion' else 'a Tomato'} (looks like {label}).",
            }
        if label in OTHER_OBJECTS_IMAGENET and prob >= 0.45:
            return {
                "is_valid": False,
                "reason": "non_produce_object",
                "detected_other": label,
                "message": f"This image is not {'an Onion' if comm == 'onion' else 'a Tomato'} (looks like {label}).",
            }

    if comm == "tomato":
        # Require at least one confident tomato detection (>= 0.55)
        strong_dets = [d for d in detections if float(d.get("detector_confidence", d.get("model_confidence", 0.0))) >= 0.55]
        if not strong_dets:
            return {
                "is_valid": False,
                "reason": "no_confident_tomato",
                "message": "This image is not a Tomato (no tomatoes detected with sufficient confidence).",
            }
        # Reject clearly different fruits if ImageNet is confident (>= 0.35) and YOLO isn't overwhelmingly sure
        max_det_conf = max(float(d.get("detector_confidence", 0.0)) for d in strong_dets)
        for label, prob in inet_preds:
            if label in {"pomegranate", "granny smith", "head cabbage", "bell pepper"} and prob >= 0.35 and max_det_conf < 0.85:
                return {
                    "is_valid": False,
                    "reason": "other_fruit",
                    "detected_other": label,
                    "message": f"This image is not a Tomato (looks like {label}).",
                }
        # Chikoo / sapota / sandy-brown fruit guard on detected boxes
        brown_vals = []
        for d in strong_dets:
            prof = _crop_color_profile(image_bgr, d.get("contour"))
            brown_vals.append(prof["brown_pct"])
        avg_brown = float(np.mean(brown_vals)) if brown_vals else 0.0
        non_rotten_high = any(
            d.get("model_class") in ("ripe", "half_ripe", "unripe") and float(d.get("model_confidence", 0.0)) >= 0.85
            for d in strong_dets
        )
        if avg_brown >= 55.0 and not non_rotten_high:
            return {
                "is_valid": False,
                "reason": "brown_non_tomato",
                "message": "This image is not a Tomato (detected a brown-skinned fruit such as chikoo/sapota or potato).",
            }
        return {"is_valid": True, "message": "Verified Tomato batch."}

    # Commodity == "onion"
    # 2a. Cross-check with Tomato YOLO26s detector to catch tomatoes uploaded on the Onion page!
    det_path = TOMATO_WEIGHTS_DIR / "detector_yolo26s_best.pt"
    if det_path.exists():
        try:
            t_det = _load_yolo(det_path)
            t_res = t_det.predict(image_bgr, imgsz=640, conf=0.60, verbose=False)[0]
            if t_res.boxes is not None and len(t_res.boxes) > 0:
                return {
                    "is_valid": False,
                    "reason": "tomato_on_onion_page",
                    "message": "This image is not an Onion — it appears to contain Tomatoes. Please switch to the Tomato tab.",
                }
        except Exception:
            pass

    for label, prob in inet_preds:
        if label in {"granny smith", "bell pepper", "pomegranate", "head cabbage"} and prob >= 0.30:
            return {
                "is_valid": False,
                "reason": "other_fruit",
                "detected_other": label,
                "message": f"This image is not an Onion (looks like {label}).",
            }

    if not detections:
        return {
            "is_valid": False,
            "reason": "no_onion_detected",
            "message": "This image is not an Onion (no onions detected).",
        }

    # 2b. When using OpenCV watershed fallback, validate onion skin color vs chikoo/green/citrus fruits
    if "Fallback" in backend:
        profs = [_crop_color_profile(image_bgr, d.get("contour")) for d in detections]
        avg_green = float(np.mean([p["green_pct"] for p in profs]))
        avg_brown = float(np.mean([p["brown_pct"] for p in profs]))
        avg_citrus = float(np.mean([p["citrus_pct"] for p in profs]))
        avg_onion = float(np.mean([p["onion_skin_pct"] for p in profs]))

        if avg_green > 50.0 and avg_onion < 12.0:
            return {
                "is_valid": False,
                "reason": "green_non_onion",
                "message": "This image is not an Onion (detected green fruit or vegetable).",
            }
        if avg_citrus > 42.0:
            return {
                "is_valid": False,
                "reason": "citrus_non_onion",
                "message": "This image is not an Onion (detected yellow/orange citrus fruit).",
            }
        if avg_brown > 45.0 and avg_onion < 18.0:
            return {
                "is_valid": False,
                "reason": "brown_non_onion",
                "message": "This image is not an Onion (detected a brown-skinned fruit such as chikoo/sapota or potato).",
            }

    return {"is_valid": True, "message": "Verified Onion batch."}


def _load_yolo(weights_path: Path) -> Any:
    key = str(weights_path.resolve())
    if key not in _YOLO_CACHE:
        from ultralytics import YOLO

        _YOLO_CACHE[key] = YOLO(key)
    return _YOLO_CACHE[key]


def _get_tomato_det_threshold(default: float = 0.25) -> float:
    th_path = TOMATO_WEIGHTS_DIR / "thresholds.json"
    if not th_path.exists():
        return default
    try:
        raw = json.loads(th_path.read_text(encoding="utf-8"))
        if isinstance(raw, (int, float)):
            return float(raw)
        if isinstance(raw, dict):
            for k in ("det_conf", "conf", "confidence", "threshold", "best_threshold", "detector"):
                val = raw.get(k)
                if isinstance(val, (int, float)):
                    return float(val)
                if isinstance(val, dict):
                    for subk in ("conf", "threshold", "best_conf"):
                        if isinstance(val.get(subk), (int, float)):
                            return float(val[subk])
    except Exception:
        pass
    return default


def compute_hsv_metrics(image_bgr: np.ndarray, contour: np.ndarray) -> dict[str, Any]:
    """Compute HSV rot/sprout ratios and internal defect bounding boxes inside a contour."""
    h, w = image_bgr.shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [contour.astype(np.int32)], -1, 255, thickness=-1)
    total_px = int(np.count_nonzero(mask))
    if total_px == 0:
        return {
            "rot_pct": 0.0,
            "sprout_pct": 0.0,
            "mean_hue": 0.0,
            "mean_sat": 0.0,
            "mean_val": 0.0,
            "defect_boxes": [],
        }

    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    in_mask = mask > 0
    rot_2d = in_mask & (v_ch < 52) & (s_ch < 130)
    sprout_2d = in_mask & (h_ch >= 35) & (h_ch <= 85) & (s_ch >= 55) & (v_ch >= 45)

    defect_boxes: list[dict[str, Any]] = []
    min_blob = max(18, int(total_px * 0.008))
    for label, bin_mask in (("rot", rot_2d), ("sprout", sprout_2d)):
        u8 = (bin_mask.astype(np.uint8)) * 255
        cnts, _ = cv2.findContours(u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in sorted(cnts, key=cv2.contourArea, reverse=True)[:4]:
            if cv2.contourArea(c) >= min_blob:
                bx, by, bw, bh = cv2.boundingRect(c)
                defect_boxes.append({"type": label, "bbox": [int(bx), int(by), int(bx + bw), int(by + bh)]})

    reg_h = h_ch[in_mask]
    reg_s = s_ch[in_mask]
    reg_v = v_ch[in_mask]

    return {
        "rot_pct": round((float(np.count_nonzero(rot_2d)) / total_px) * 100.0, 2),
        "sprout_pct": round((float(np.count_nonzero(sprout_2d)) / total_px) * 100.0, 2),
        "mean_hue": round(float(np.mean(reg_h)), 1),
        "mean_sat": round(float(np.mean(reg_s)), 1),
        "mean_val": round(float(np.mean(reg_v)), 1),
        "defect_boxes": defect_boxes,
    }


def _estimate_px_per_mm(
    image_bgr: np.ndarray,
    raw_items: list[dict[str, Any]],
    reference_diameter_mm: float | None = None,
) -> tuple[float, str]:
    """Estimate pixels-per-mm using optional coin calibration or fallback image scale."""
    h, w = image_bgr.shape[:2]
    if reference_diameter_mm and reference_diameter_mm > 0:
        # Attempt to locate a circular reference coin (e.g. Rs 5 coin = 23 mm)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=max(20, min(h, w) // 8),
            param1=100,
            param2=38,
            minRadius=max(10, min(h, w) // 40),
            maxRadius=max(25, min(h, w) // 6),
        )
        if circles is not None and len(circles[0]) > 0:
            # Pick smallest high-confidence circle as coin candidate
            radii = sorted(float(c[2]) for c in circles[0])
            coin_px_diam = 2.0 * radii[0]
            if coin_px_diam > 10.0:
                return coin_px_diam / float(reference_diameter_mm), f"coin_calibrated ({reference_diameter_mm:.1f} mm)"
        # Fallback when reference_diameter_mm passed without detectable coin circle
        return (min(h, w) * 0.14) / float(reference_diameter_mm), f"reference_scale ({reference_diameter_mm:.1f} mm)"

    # Standard tabletop framing assumption (~240 mm field width, clamped so typical crops read 35-70 mm)
    if raw_items:
        med_px = float(np.median([it["pixel_diameter"] for it in raw_items]))
        default_scale = max(h, w) / 240.0
        est_mm = med_px / default_scale
        if 25.0 <= est_mm <= 95.0:
            return default_scale, "estimated_field_scale"
        # Normalize single close-up crop images to a realistic 54 mm nominal bulb/fruit scale
        return med_px / 54.0, "closeup_normalized_scale"
    return max(h, w) / 240.0, "estimated_field_scale"


def _ellipse_contour_from_bbox(x1: float, y1: float, x2: float, y2: float) -> np.ndarray:
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    rx = max((x2 - x1) / 2.0, 2.0)
    ry = max((y2 - y1) / 2.0, 2.0)
    angles = np.linspace(0, 2 * math.pi, 32, endpoint=False)
    pts = np.stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)], axis=1)
    return pts.astype(np.int32).reshape((-1, 1, 2))


def _detect_onion_roboflow(image_bgr: np.ndarray, confidence: float) -> list[dict[str, Any]] | None:
    """Tier 1: Roboflow hosted instance segmentation (onion-grading/7)."""
    api_key = os.getenv("ROBOFLOW_API_KEY", "").strip()
    model_id = os.getenv("ROBOFLOW_MODEL_ID", "onion-grading/7").strip()
    if not api_key or api_key.startswith("hf_"):
        return None

    ok, enc = cv2.imencode(".jpg", image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    if not ok:
        return None
    b64_img = base64.b64encode(enc.tobytes()).decode("ascii")
    conf_pct = max(1, min(99, int(round(confidence * 100))))

    for base_url in (
        "https://serverless.roboflow.com",
        "https://outline.roboflow.com",
        "https://detect.roboflow.com",
    ):
        url = f"{base_url}/{model_id}?api_key={api_key}&confidence={conf_pct}"
        try:
            resp = requests.post(
                url,
                data=b64_img,
                headers={"Content-Type": "application/x-www-form-urlencoded"},
                timeout=20,
            )
            if resp.status_code != 200:
                continue
            payload = resp.json()
            preds = payload.get("predictions") or []
            results: list[dict[str, Any]] = []
            for idx, pred in enumerate(preds, start=1):
                pts = pred.get("points")
                cx = float(pred.get("x", 0.0))
                cy = float(pred.get("y", 0.0))
                bw = float(pred.get("width", 0.0))
                bh = float(pred.get("height", 0.0))
                x1, y1, x2, y2 = cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0

                if isinstance(pts, list) and len(pts) >= 3:
                    contour = np.array(
                        [[int(round(p["x"])), int(round(p["y"]))] for p in pts],
                        dtype=np.int32,
                    ).reshape((-1, 1, 2))
                    pixel_area = float(cv2.contourArea(contour))
                    (_, _), radius = cv2.minEnclosingCircle(contour)
                    pixel_diam = float(2.0 * radius)
                else:
                    contour = _ellipse_contour_from_bbox(x1, y1, x2, y2)
                    pixel_area = float(bw * bh * math.pi / 4.0)
                    pixel_diam = float(max(bw, bh))

                results.append(
                    {
                        "item_id": idx,
                        "pixel_area": round(pixel_area, 1),
                        "pixel_diameter": round(pixel_diam, 2),
                        "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                        "contour": contour,
                        "model_class": str(pred.get("class") or "Class 1"),
                        "model_confidence": round(float(pred.get("confidence", 0.0)), 4),
                        "hsv_metrics": compute_hsv_metrics(image_bgr, contour),
                    }
                )
            return results
        except Exception:
            continue
    return None


def _detect_onion_local_yolo(image_bgr: np.ndarray, confidence: float) -> list[dict[str, Any]] | None:
    """Tier 2: Optional local YOLO weights in models/onion/."""
    pt_files = sorted(ONION_MODELS_DIR.rglob("*.pt")) if ONION_MODELS_DIR.exists() else []
    if not pt_files:
        return None
    model = _load_yolo(pt_files[0])
    res = model.predict(image_bgr, imgsz=640, conf=confidence, verbose=False)[0]
    results: list[dict[str, Any]] = []
    boxes = res.boxes
    masks = res.masks
    if boxes is None or len(boxes) == 0:
        return []
    for idx in range(len(boxes)):
        x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[idx].tolist()]
        cls_id = int(boxes.cls[idx].item())
        conf_v = float(boxes.conf[idx].item())
        cls_name = str(res.names.get(cls_id, "Class 1"))
        if masks is not None and idx < len(masks.xy) and len(masks.xy[idx]) >= 3:
            contour = np.asarray(masks.xy[idx], dtype=np.int32).reshape((-1, 1, 2))
            pixel_area = float(cv2.contourArea(contour))
            (_, _), radius = cv2.minEnclosingCircle(contour)
            pixel_diam = float(2.0 * radius)
        else:
            contour = _ellipse_contour_from_bbox(x1, y1, x2, y2)
            pixel_area = float((x2 - x1) * (y2 - y1) * math.pi / 4.0)
            pixel_diam = float(max(x2 - x1, y2 - y1))
        results.append(
            {
                "item_id": idx + 1,
                "pixel_area": round(pixel_area, 1),
                "pixel_diameter": round(pixel_diam, 2),
                "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                "contour": contour,
                "model_class": cls_name,
                "model_confidence": round(conf_v, 4),
                "hsv_metrics": compute_hsv_metrics(image_bgr, contour),
            }
        )
    return results


def _detect_onion_opencv_watershed(image_bgr: np.ndarray) -> list[dict[str, Any]]:
    """Tier 3: Offline OpenCV Otsu + watershed contour segmentation fallback."""
    h, w = image_bgr.shape[:2]
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # Flip mask if background got selected (>75% foreground)
    if np.count_nonzero(thresh) > 0.75 * h * w:
        thresh = cv2.bitwise_not(thresh)

    kernel = np.ones((5, 5), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    dist = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist, 0.35 * float(dist.max() or 1.0), 255, 0)
    sure_fg = np.uint8(sure_fg)
    contours, _ = cv2.findContours(opening, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = max(400.0, 0.005 * h * w)
    results: list[dict[str, Any]] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True):
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        (_, _), radius = cv2.minEnclosingCircle(cnt)
        results.append(
            {
                "item_id": len(results) + 1,
                "pixel_area": round(area, 1),
                "pixel_diameter": round(float(2.0 * radius), 2),
                "bbox": [int(x), int(y), int(x + bw), int(y + bh)],
                "contour": cnt.astype(np.int32),
                "model_class": "Class 1",
                "model_confidence": 0.50,
                "hsv_metrics": compute_hsv_metrics(image_bgr, cnt),
            }
        )
    return results


def _detect_tomato_two_stage(image_bgr: np.ndarray, confidence: float | None = None) -> list[dict[str, Any]]:
    """Two-stage local Tomato pipeline: YOLO26s detector (640px) -> 10% padded 160px classifier."""
    det_path = TOMATO_WEIGHTS_DIR / "detector_yolo26s_best.pt"
    cls_path = TOMATO_WEIGHTS_DIR / "ripeness_yolo26s-cls_best.pt"
    if not det_path.exists() or not cls_path.exists():
        raise FileNotFoundError(
            f"Tomato pre-trained weights missing in {TOMATO_WEIGHTS_DIR}. "
            "Run scripts/download_pretrained_models.py first."
        )

    detector = _load_yolo(det_path)
    classifier = _load_yolo(cls_path)
    det_conf = float(confidence) if confidence is not None else _get_tomato_det_threshold(0.25)

    h, w = image_bgr.shape[:2]
    det_res = detector.predict(image_bgr, imgsz=640, conf=det_conf, verbose=False)[0]
    boxes = det_res.boxes
    if boxes is None or len(boxes) == 0:
        return []

    results: list[dict[str, Any]] = []
    for idx in range(len(boxes)):
        x1, y1, x2, y2 = [float(v) for v in boxes.xyxy[idx].tolist()]
        bw = max(x2 - x1, 2.0)
        bh = max(y2 - y1, 2.0)

        # Stage 2: 10% padded crop resized to 160x160
        pad_x = 0.10 * bw
        pad_y = 0.10 * bh
        cx1 = max(0, int(math.floor(x1 - pad_x)))
        cy1 = max(0, int(math.floor(y1 - pad_y)))
        cx2 = min(w, int(math.ceil(x2 + pad_x)))
        cy2 = min(h, int(math.ceil(y2 + pad_y)))

        crop = image_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            continue
        crop_160 = cv2.resize(crop, (160, 160), interpolation=cv2.INTER_LINEAR)
        cls_res = classifier.predict(crop_160, imgsz=160, verbose=False)[0]

        probs = cls_res.probs
        top1_idx = int(probs.top1)
        top1_conf = float(probs.top1conf.item()) if hasattr(probs.top1conf, "item") else float(probs.top1conf)
        raw_cls = str(cls_res.names.get(top1_idx, "ripe")).strip().lower()
        norm_cls = "unripe" if raw_cls == "raw" else raw_cls

        # Full 4-class probability distribution for XAI Specimen Card
        class_probs: dict[str, float] = {"unripe": 0.0, "half_ripe": 0.0, "ripe": 0.0, "rotten": 0.0}
        try:
            prob_vec = probs.data.tolist() if hasattr(probs.data, "tolist") else list(probs.data)
            for cid, pval in enumerate(prob_vec):
                cname = str(cls_res.names.get(cid, "")).strip().lower()
                cname = "unripe" if cname == "raw" else cname
                if cname in class_probs:
                    class_probs[cname] = round(float(pval) * 100.0, 1)
        except Exception:
            class_probs[norm_cls] = round(top1_conf * 100.0, 1)

        contour = _ellipse_contour_from_bbox(x1, y1, x2, y2)
        pixel_area = float(bw * bh * math.pi / 4.0)
        pixel_diam = float(max(bw, bh))
        hsv_m = compute_hsv_metrics(image_bgr, contour)
        defects = list(hsv_m.get("defect_boxes") or [])
        if norm_cls == "rotten" and not defects:
            defects.append({"type": "rotten", "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))]})

        results.append(
            {
                "item_id": len(results) + 1,
                "pixel_area": round(pixel_area, 1),
                "pixel_diameter": round(pixel_diam, 2),
                "bbox": [int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))],
                "contour": contour,
                "model_class": norm_cls,
                "model_confidence": round(top1_conf, 4),
                "detector_confidence": round(float(boxes.conf[idx].item()), 4),
                "class_probs": class_probs,
                "defect_boxes": defects,
                "hsv_metrics": hsv_m,
            }
        )
    return results


def detect_and_measure(
    image_bgr: np.ndarray,
    commodity: str = "onion",
    reference_diameter_mm: float | None = None,
    confidence: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Detect and measure onions or tomatoes in a BGR image with standardized output."""
    comm = commodity.strip().lower()
    if comm not in ("onion", "tomato"):
        raise ValueError(f"Unsupported commodity: {commodity!r}. Expected 'onion' or 'tomato'.")

    backend = ""
    if comm == "onion":
        rf_conf = float(confidence) if confidence is not None else float(os.getenv("ROBOFLOW_CONFIDENCE", "0.40"))
        raw_items = _detect_onion_roboflow(image_bgr, confidence=rf_conf)
        if raw_items is not None:
            backend = f"Roboflow Hosted ({os.getenv('ROBOFLOW_MODEL_ID', 'onion-grading/7')})"
        else:
            raw_items = _detect_onion_local_yolo(image_bgr, confidence=rf_conf)
            if raw_items is not None:
                backend = "Local YOLO (models/onion/)"
            else:
                raw_items = _detect_onion_opencv_watershed(image_bgr)
                backend = "OpenCV Watershed Fallback (Offline)"
    else:
        raw_items = _detect_tomato_two_stage(image_bgr, confidence=confidence)
        backend = "Local Two-Stage YOLO26s (detector 640px + ripeness-cls 160px)"

    h, w = image_bgr.shape[:2]
    px_per_mm, cal_mode = _estimate_px_per_mm(image_bgr, raw_items, reference_diameter_mm=reference_diameter_mm)
    for item in raw_items:
        item["max_diameter"] = round(float(item["pixel_diameter"]) / max(px_per_mm, 1e-4), 2)
        cnt = item.get("contour")
        if cnt is not None and len(cnt) >= 3:
            pts = np.asarray(cnt, dtype=np.int32).reshape((-1, 2))
            # Downsample dense contours slightly for fast JSON/canvas rendering
            step = max(1, len(pts) // 36)
            item["polygon"] = [[int(pt[0]), int(pt[1])] for pt in pts[::step]]
        else:
            item["polygon"] = []
        if "defect_boxes" not in item:
            item["defect_boxes"] = list((item.get("hsv_metrics") or {}).get("defect_boxes") or [])

    meta = {
        "commodity": comm,
        "backend": backend,
        "px_per_mm": round(px_per_mm, 3),
        "calibration_mode": cal_mode,
        "image_size": [int(w), int(h)],
        "count": len(raw_items),
    }
    return raw_items, meta


def annotate_detections(image_bgr: np.ndarray, graded_items: list[dict[str, Any]]) -> np.ndarray:
    """Draw color-coded contours, bounding boxes, and grade labels on a copy of the image."""
    vis = image_bgr.copy()
    grade_colors = {
        "Grade A": (34, 153, 84),   # green (BGR)
        "Grade B": (18, 156, 243),  # amber
        "Grade C": (12, 88, 234),   # orange
        "Grade D": (38, 38, 220),   # red
    }
    for item in graded_items:
        grade = str(item.get("grade", "Grade B"))
        color = grade_colors.get(grade, (120, 120, 120))
        contour = item.get("contour")
        if contour is not None and len(contour) >= 3:
            cv2.drawContours(vis, [np.asarray(contour, dtype=np.int32)], -1, color, 2)
        bbox = item.get("bbox")
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label_cls = item.get("ripeness_class") or item.get("model_class") or ""
            conf = float(item.get("model_confidence", 0.0)) * 100.0
            diam = float(item.get("max_diameter", 0.0))
            tag = f"#{item['item_id']} {grade} | {label_cls} {conf:.0f}% ({diam:.0f}mm)"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)
            ty = max(th + 6, y1 - 4)
            cv2.rectangle(vis, (x1, ty - th - 6), (x1 + tw + 8, ty + 2), color, -1)
            cv2.putText(
                vis,
                tag,
                (x1 + 4, ty - 3),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
    return vis
