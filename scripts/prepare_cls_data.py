"""Build a combined classification dataset for MobileNetV3-Large fine-tuning.

Combines:
1. Cropped e-waste objects from the local GIZ YOLO dataset (7 e-waste classes).
2. Non-e-waste classes from garythung/trashnet on Hugging Face (6 classes:
   cardboard, glass, metal, paper, plastic, trash).

Output layout:
  data/cls/{train,val,test}/<class_name>/*.jpg
  data/cls/meta.json
"""
import json
import random
import shutil
import tarfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "cls"
CACHE = DATA / "trashnet_cache"
PCB_CACHE = DATA / "pcb_cache"

MAX_SIDE = 384
PAD_RATIO = 0.12
MIN_BOX_PX = 24
# Cap TrashNet and PCB per class per split to stay balanced with GIZ (~110-200 train/class).
TRASHNET_CAP = {"train": 220, "val": 50, "test": 50}
PCB_CAP = {"train": 220, "val": 50, "test": 50}
TRASHNET_SHARE = (0.70, 0.15, 0.15)


def save_resized(img: Image.Image, dest: Path) -> None:
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest, "JPEG", quality=88)


def extract_giz_crops() -> tuple[list[str], dict[str, Counter]]:
    cfg_path = DATA / "ewaste.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError("data/ewaste.yaml not found. Run scripts/prepare_open_data.py first.")
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    raw = Path(cfg["path"])
    names = list(cfg["names"])
    counts = {sp: Counter() for sp in ("train", "val", "test")}

    for split in ("train", "val", "test"):
        img_dir = raw / split / "images"
        lbl_dir = raw / split / "labels"
        for lbl_path in sorted(lbl_dir.glob("*.txt")):
            rows = [line.strip() for line in lbl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if not rows:
                continue
            img_path = img_dir / f"{lbl_path.stem}.jpg"
            if not img_path.exists():
                candidates = list(img_dir.glob(f"{lbl_path.stem}.*"))
                if not candidates:
                    continue
                img_path = candidates[0]
            with Image.open(img_path) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
                w, h = im.size
                for idx, row in enumerate(rows):
                    parts = row.split()
                    cls_id = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                    px_w, px_h = bw * w, bh * h
                    if px_w < MIN_BOX_PX or px_h < MIN_BOX_PX:
                        continue
                    pad_x, pad_y = px_w * PAD_RATIO, px_h * PAD_RATIO
                    x1 = max(0, int(xc * w - px_w / 2 - pad_x))
                    y1 = max(0, int(yc * h - px_h / 2 - pad_y))
                    x2 = min(w, int(xc * w + px_w / 2 + pad_x))
                    y2 = min(h, int(yc * h + px_h / 2 + pad_y))
                    if x2 - x1 < MIN_BOX_PX or y2 - y1 < MIN_BOX_PX:
                        continue
                    cls_name = names[cls_id]
                    crop = im.crop((x1, y1, x2, y2))
                    dest = OUT / split / cls_name / f"{lbl_path.stem}_{idx}.jpg"
                    save_resized(crop, dest)
                    counts[split][cls_name] += 1
    return names, counts


def extract_trashnet() -> tuple[list[str], dict[str, Counter]]:
    zip_path = Path(hf_hub_download(
        "garythung/trashnet",
        "dataset-resized.zip",
        repo_type="dataset",
        local_dir=CACHE,
    ))
    by_class: dict[str, list[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.namelist():
            if member.endswith("/") or "__MACOSX" in member:
                continue
            p = Path(member)
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            # Paths inside zip look like dataset-resized/plastic/plastic1.jpg
            cls_name = p.parent.name.lower()
            by_class[cls_name].append(member)

        rng = random.Random(42)
        counts = {sp: Counter() for sp in ("train", "val", "test")}
        for cls_name, members in sorted(by_class.items()):
            members = sorted(members)
            rng.shuffle(members)
            n = len(members)
            n_train = int(n * TRASHNET_SHARE[0])
            n_val = int(n * TRASHNET_SHARE[1])
            splits = {
                "train": members[:n_train][:TRASHNET_CAP["train"]],
                "val": members[n_train:n_train + n_val][:TRASHNET_CAP["val"]],
                "test": members[n_train + n_val:][:TRASHNET_CAP["test"]],
            }
            for split, items in splits.items():
                for i, member in enumerate(items):
                    with zf.open(member) as f:
                        with Image.open(f) as im:
                            im = ImageOps.exif_transpose(im)
                            dest = OUT / split / cls_name / f"tn_{cls_name}_{i:04d}.jpg"
                            save_resized(im, dest)
                    counts[split][cls_name] += 1
    return sorted(by_class.keys()), counts


def extract_circuit_boards() -> tuple[list[str], dict[str, Counter]]:
    """Download open PCB dataset from Hugging Face and add as Circuit_Boards e-waste class."""
    tar_path = Path(hf_hub_download(
        "Francesco/printed-circuit-board",
        "dataset.tar.gz",
        repo_type="dataset",
        local_dir=PCB_CACHE,
    ))
    cls_name = "Circuit_Boards"
    counts = {sp: Counter() for sp in ("train", "val", "test")}
    by_split: dict[str, list[tarfile.TarInfo]] = {"train": [], "val": [], "test": []}
    unassigned: list[tarfile.TarInfo] = []

    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            p = Path(member.name)
            if p.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            parts_lower = {part.lower() for part in p.parts}
            if "train" in parts_lower:
                by_split["train"].append(member)
            elif "valid" in parts_lower or "val" in parts_lower or "validation" in parts_lower:
                by_split["val"].append(member)
            elif "test" in parts_lower:
                by_split["test"].append(member)
            else:
                unassigned.append(member)

        rng = random.Random(42)
        if not any(by_split.values()) and unassigned:
            unassigned.sort(key=lambda m: m.name)
            rng.shuffle(unassigned)
            n = len(unassigned)
            n_tr = int(n * 0.70)
            n_va = int(n * 0.15)
            by_split["train"] = unassigned[:n_tr]
            by_split["val"] = unassigned[n_tr:n_tr + n_va]
            by_split["test"] = unassigned[n_tr + n_va:]

        for split, members in by_split.items():
            members.sort(key=lambda m: m.name)
            rng.shuffle(members)
            for i, member in enumerate(members[:PCB_CAP[split]]):
                f = tf.extractfile(member)
                if f is None:
                    continue
                with Image.open(f) as im:
                    im = ImageOps.exif_transpose(im)
                    dest = OUT / split / cls_name / f"pcb_{i:04d}.jpg"
                    save_resized(im, dest)
                counts[split][cls_name] += 1

    return [cls_name], counts


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True, exist_ok=True)

    print("Extracting GIZ e-waste crops...", flush=True)
    ewaste_classes, giz_counts = extract_giz_crops()
    print("Downloading and splitting PCB circuit board images...", flush=True)
    pcb_classes, pcb_counts = extract_circuit_boards()
    print("Downloading and splitting TrashNet non-e-waste classes...", flush=True)
    non_ewaste_classes, tn_counts = extract_trashnet()

    all_ewaste = sorted(set(ewaste_classes) | set(pcb_classes))
    all_classes = sorted(set(all_ewaste) | set(non_ewaste_classes))
    split_counts = {}
    for split in ("train", "val", "test"):
        merged = dict(sorted((giz_counts[split] + pcb_counts[split] + tn_counts[split]).items()))
        split_counts[split] = merged
        print(f"  {split}: {sum(merged.values())} images -> {merged}", flush=True)

    meta = {
        "classes": all_classes,
        "ewaste_classes": all_ewaste,
        "non_ewaste_classes": sorted(non_ewaste_classes),
        "counts": split_counts,
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved combined dataset to {OUT} ({len(all_classes)} classes).", flush=True)


if __name__ == "__main__":
    main()
