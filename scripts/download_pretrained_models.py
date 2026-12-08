"""Download pre-trained Tomato Ripeness & Rot weights from Hugging Face Hub.

Fetches from ``ParsaVictor/tomato-ripeness-yolo26`` into ``models/tomato/``:
- ``weights/detector_yolo26s_best.pt`` (Stage-1 tomato detector, 640px)
- ``weights/ripeness_yolo26s-cls_best.pt`` (Stage-2 4-class ripeness classifier, 160px)
- ``weights/thresholds.json`` (validation detection threshold)
- ``weights/rotten_check.npz`` (optional secondary rotten verification embedding head)

Also checks ``models/onion/`` for any optional local onion segmentation weights.
"""

from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from pathlib import Path
import sys

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"
TOMATO_MODELS_DIR = MODELS_DIR / "tomato"
ONION_MODELS_DIR = MODELS_DIR / "onion"

REPO_ID = "ParsaVictor/tomato-ripeness-yolo26"
REQUIRED_FILES = [
    "weights/detector_yolo26s_best.pt",
    "weights/ripeness_yolo26s-cls_best.pt",
    "weights/thresholds.json",
]
OPTIONAL_FILES = [
    "weights/rotten_check.npz",
]


def download_tomato_weights() -> list[Path]:
    """Download required and optional Tomato YOLO26 weights into models/tomato/."""
    TOMATO_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ONION_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    load_dotenv(ROOT / ".env", override=False)
    token = os.getenv("HF_TOKEN") or None

    downloaded: list[Path] = []
    for rel_file in REQUIRED_FILES:
        print(f"[HF] Downloading {REPO_ID}/{rel_file} -> {TOMATO_MODELS_DIR}")
        local_path = Path(
            hf_hub_download(
                repo_id=REPO_ID,
                filename=rel_file,
                local_dir=str(TOMATO_MODELS_DIR),
                token=token,
            )
        )
        size_mb = local_path.stat().st_size / (1024 * 1024)
        print(f"[OK] {local_path.relative_to(ROOT)} ({size_mb:.2f} MB)")
        downloaded.append(local_path)

    for rel_file in OPTIONAL_FILES:
        try:
            print(f"[HF] Checking optional {REPO_ID}/{rel_file} -> {TOMATO_MODELS_DIR}")
            local_path = Path(
                hf_hub_download(
                    repo_id=REPO_ID,
                    filename=rel_file,
                    local_dir=str(TOMATO_MODELS_DIR),
                    token=token,
                )
            )
            size_mb = local_path.stat().st_size / (1024 * 1024)
            print(f"[OK] {local_path.relative_to(ROOT)} ({size_mb:.2f} MB)")
            downloaded.append(local_path)
        except EntryNotFoundError:
            print(f"[SKIP] Optional file not present in repo: {rel_file}")
        except Exception as exc:
            print(f"[SKIP] Optional file {rel_file} unavailable: {type(exc).__name__}")

    local_onion = sorted(ONION_MODELS_DIR.rglob("*.pt"))
    if local_onion:
        print(f"[Onion] Found local weights: {[str(p.relative_to(ROOT)) for p in local_onion]}")
    else:
        print("[Onion] No local .pt weights in models/onion/ (will use Roboflow hosted onion-grading/7).")
    return downloaded


def main() -> int:
    download_tomato_weights()
    return 0


if __name__ == "__main__":
    sys.exit(main())
