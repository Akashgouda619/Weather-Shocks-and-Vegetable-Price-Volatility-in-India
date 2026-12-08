"""Download, extract, and verify Onion & Tomato CV datasets for Phase 1.

Downloads:
1. Onion Instance Segmentation dataset from Roboflow Universe
   (workspace="edward-csxhu", project="onion-grading", latest version, yolov8)
   into ``datasets/onion_grading/``.
2. Tomato Ripeness & Rot dataset from Hugging Face Hub
   (repo_id="AGK619/tomato-ripeness-detection") into ``datasets/tomato_ripeness/``,
   extracting any ``.zip`` archives automatically.

Normalizes ``data.yaml`` paths for both datasets and prints split image counts
and class names.
"""

from __future__ import annotations

import argparse
import os
import os as _os
_os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from pathlib import Path
import sys
import zipfile

from dotenv import load_dotenv
from huggingface_hub import snapshot_download
from roboflow import Roboflow
import yaml

ROOT = Path(__file__).resolve().parent.parent
DATASETS_DIR = ROOT / "datasets"
ONION_DIR = DATASETS_DIR / "onion_grading"
TOMATO_DIR = DATASETS_DIR / "tomato_ripeness"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_and_verify_env(env_path: Path) -> None:
    """Load .env and verify ROBOFLOW_API_KEY and HF_TOKEN exist without printing secrets."""
    if env_path.exists():
        load_dotenv(env_path, override=False)
        # Fallback parser for KEY: VALUE lines if any exist
        for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            if ":" in line and "=" not in line.split(":", 1)[0]:
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip().strip('"').strip("'")
                if k in ("ROBOFLOW_API_KEY", "HF_TOKEN") and k not in os.environ and v:
                    os.environ[k] = v

    missing = [k for k in ("ROBOFLOW_API_KEY", "HF_TOKEN") if not os.environ.get(k, "").strip()]
    if missing:
        raise RuntimeError(f"Missing required environment variable(s) in .env: {', '.join(missing)}")
    print("[ENV] Verified ROBOFLOW_API_KEY and HF_TOKEN are loaded.")


def download_onion_dataset() -> Path:
    """Download the latest Roboflow Universe onion-grading dataset in YOLOv8 format."""
    ONION_DIR.mkdir(parents=True, exist_ok=True)
    rf = Roboflow(api_key=os.environ["ROBOFLOW_API_KEY"])
    project = rf.workspace("edward-csxhu").project("onion-grading")
    versions = project.versions()
    if not versions:
        raise RuntimeError("No versions returned for edward-csxhu/onion-grading.")

    latest_ver_obj = max(versions, key=lambda v: int(str(v.version)))
    latest_ver = int(str(latest_ver_obj.version))
    print(f"[Roboflow] Downloading edward-csxhu/onion-grading v{latest_ver} (yolov8) -> {ONION_DIR}")
    dataset = project.version(latest_ver).download("yolov8", location=str(ONION_DIR), overwrite=True)
    return Path(dataset.location)


def download_tomato_dataset() -> Path:
    """Download AGK619/tomato-ripeness-detection from Hugging Face and extract zips."""
    TOMATO_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[HuggingFace] Downloading AGK619/tomato-ripeness-detection -> {TOMATO_DIR}")
    snapshot_download(
        repo_id="AGK619/tomato-ripeness-detection",
        repo_type="dataset",
        local_dir=str(TOMATO_DIR),
        token=os.getenv("HF_TOKEN"),
    )

    zip_files = sorted(TOMATO_DIR.rglob("*.zip"))
    if zip_files:
        for zpath in zip_files:
            print(f"[Extract] Extracting {zpath.relative_to(ROOT)} -> {TOMATO_DIR}")
            with zipfile.ZipFile(zpath, "r") as zf:
                zf.extractall(TOMATO_DIR)
    else:
        print("[Extract] No .zip archives found in tomato_ripeness.")
    return TOMATO_DIR


def _find_data_yaml(dataset_dir: Path) -> Path:
    direct = dataset_dir / "data.yaml"
    if direct.exists():
        return direct
    matches = sorted(dataset_dir.rglob("data.yaml"))
    if not matches:
        raise FileNotFoundError(f"Could not find data.yaml inside {dataset_dir}")
    return matches[0]


def _resolve_split_dir(base_dir: Path, configured: str | None, split_name: str) -> Path | None:
    candidates: list[Path] = []
    if configured:
        cfg_path = Path(configured)
        if cfg_path.is_absolute():
            candidates.append(cfg_path)
        else:
            candidates.append((base_dir / cfg_path).resolve())
            cleaned = configured.lstrip("./\\")
            while cleaned.startswith("../") or cleaned.startswith("..\\"):
                cleaned = cleaned[3:]
            candidates.append((base_dir / cleaned).resolve())

    split_aliases = ["valid", "val"] if split_name == "val" else [split_name]
    for alias in split_aliases:
        candidates.extend(
            [
                base_dir / alias / "images",
                base_dir / "images" / alias,
                base_dir / alias,
            ]
        )

    for cand in candidates:
        if cand.exists() and cand.is_dir():
            if (cand / "images").is_dir() and any(
                p.suffix.lower() in IMAGE_EXTS for p in (cand / "images").iterdir() if p.is_file()
            ):
                return cand / "images"
            if any(p.suffix.lower() in IMAGE_EXTS for p in cand.rglob("*") if p.is_file()):
                return cand
    return None


def _count_images(img_dir: Path | None) -> int:
    if img_dir is None or not img_dir.exists():
        return 0
    return sum(1 for p in img_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def verify_and_normalize_dataset(name: str, dataset_dir: Path) -> list[dict[str, object]]:
    """Normalize train/val/test paths in all data.yaml files and report split counts."""
    yaml_paths = sorted(dataset_dir.rglob("data.yaml"))
    if not yaml_paths:
        raise FileNotFoundError(f"Could not find any data.yaml inside {dataset_dir}")

    results: list[dict[str, object]] = []
    for yaml_path in yaml_paths:
        base_dir = yaml_path.parent
        data = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}

        data["path"] = str(base_dir.resolve())
        counts: dict[str, int] = {}

        for split in ("train", "val", "test"):
            resolved = _resolve_split_dir(base_dir, data.get(split), split)
            if resolved is not None:
                data[split] = resolved.relative_to(base_dir).as_posix()
                counts[split] = _count_images(resolved)
            else:
                if split in data:
                    del data[split]
                counts[split] = 0

        yaml_path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")

        raw_names = data.get("names", [])
        if isinstance(raw_names, dict):
            class_names = [str(raw_names[k]) for k in sorted(raw_names.keys(), key=lambda x: int(x))]
        else:
            class_names = [str(n) for n in raw_names]

        total = sum(counts.values())
        rel_yaml = str(yaml_path.relative_to(ROOT))
        print(f"\n[{name}] Verified {rel_yaml}")
        print(f"  path  : {data['path']}")
        print(f"  splits: train={counts['train']}, val={counts['val']}, test={counts['test']} (total={total})")
        print(f"  nc    : {len(class_names)}")
        print(f"  names : {class_names}")

        results.append(
            {
                "dataset": f"{name} ({yaml_path.parent.name})",
                "yaml_path": rel_yaml,
                "train": counts["train"],
                "val": counts["val"],
                "test": counts["test"],
                "total": total,
                "names": class_names,
            }
        )

    cls_dir = dataset_dir / "cls_tomato"
    if cls_dir.is_dir():
        cls_counts = {s: _count_images(cls_dir / s) for s in ("train", "val", "test")}
        cls_names = sorted([p.name for p in (cls_dir / "train").iterdir() if p.is_dir()]) if (cls_dir / "train").is_dir() else []
        cls_total = sum(cls_counts.values())
        print(f"\n[{name}] Verified classification crops: {cls_dir.relative_to(ROOT)}")
        print(f"  splits: train={cls_counts['train']}, val={cls_counts['val']}, test={cls_counts['test']} (total={cls_total})")
        print(f"  names : {cls_names}")
        results.append(
            {
                "dataset": f"{name} (cls_tomato)",
                "yaml_path": "N/A (folder-based cls)",
                "train": cls_counts["train"],
                "val": cls_counts["val"],
                "test": cls_counts["test"],
                "total": cls_total,
                "names": cls_names,
            }
        )

    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download and verify Onion & Tomato CV datasets.")
    parser.add_argument(
        "--only",
        choices=("all", "onion", "tomato"),
        default="all",
        help="Download both datasets (default) or only one.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Skip downloads and only normalize/verify datasets already on disk.",
    )
    args = parser.parse_args(argv)

    load_and_verify_env(ROOT / ".env")
    summaries: list[dict[str, object]] = []

    if args.only in ("all", "onion"):
        onion_loc = ONION_DIR if args.verify_only else download_onion_dataset()
        summaries.extend(verify_and_normalize_dataset("Onion Grading (Roboflow)", onion_loc))

    if args.only in ("all", "tomato"):
        tomato_loc = TOMATO_DIR if args.verify_only else download_tomato_dataset()
        summaries.extend(verify_and_normalize_dataset("Tomato Ripeness (HuggingFace)", tomato_loc))

    print("\n=== Phase 1 Dataset Summary ===")
    for item in summaries:
        print(
            f"- {item['dataset']}: train={item['train']}, val={item['val']}, "
            f"test={item['test']}, total={item['total']}, classes={item['names']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
