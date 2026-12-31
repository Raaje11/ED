"""Download the open GIZ e-waste dataset and prepare it for YOLOv8.

Source: https://huggingface.co/datasets/GIZ/e-waste-dataset-yolo-labels (CC BY 4.0, GIZ Data Lab).
No login needed. Photos are shrunk as they arrive to save disk space, the "unsure" class is left
out, and the data is split 70/15/15 into train, val and test.
"""
import random
import re
import shutil
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download
from PIL import Image, ImageOps

REPO = "GIZ/e-waste-dataset-yolo-labels"
BASE = "YOLO with Pictures"
DATA = Path(__file__).resolve().parent.parent / "data"
OUT = DATA / "giz"
TEMP = DATA / "giz_temp"
MAX_SIDE = 1280


def fetch(name):
    return Path(hf_hub_download(REPO, f"{BASE}/{name}", repo_type="dataset", local_dir=TEMP))


def taken_at(stem):
    """Capture time from names like 0a1b__PXL_20251022_113238472."""
    match = re.search(r"(\d{8})_(\d{6})", stem)
    return datetime.strptime("".join(match.groups()), "%Y%m%d%H%M%S") if match else None


def split_by_session(stems, labels):
    """Keep photos taken within a minute of each other in one split.

    Near-identical shots in both train and test would inflate the scores.
    """
    groups, previous = [], None
    for stem in sorted(stems, key=lambda s: (taken_at(s) or datetime.min, s)):
        time = taken_at(stem)
        if groups and time and previous and (time - previous).total_seconds() <= 60 and len(groups[-1]) < 8:
            groups[-1].append(stem)
        else:
            groups.append([stem])
        previous = time
    return balance(groups, labels)


def balance(groups, labels):
    """Give each group to the split that is furthest short of its classes (70/15/15)."""
    share = {"train": 0.7, "val": 0.15, "test": 0.15}
    # The key None counts photos, so background-only photos get spread out too.
    tally = [Counter([None] * len(g)) + Counter(int(r.split()[0]) for s in g for r in labels[s])
             for g in groups]
    total = sum(tally, Counter())
    have = {split: Counter() for split in share}
    order = list(range(len(groups)))
    random.Random(42).shuffle(order)
    order.sort(key=lambda i: min(total[c] for c in tally[i]))  # rare classes first
    splits = {}
    for i in order:
        def need(split):
            return sum(n * (1 - have[split][c] / (share[split] * total[c])) for c, n in tally[i].items())
        best = max(share, key=need)
        have[best] += tally[i]
        splits.update({stem: best for stem in groups[i]})
    return splits


def main():
    files = HfApi().list_repo_files(REPO, repo_type="dataset")
    images = {Path(f).stem: Path(f).name for f in files if f.startswith(f"{BASE}/images/")}
    names = [n.strip() for n in fetch("classes.txt").read_text(encoding="utf-8").split("\n") if n.strip()]
    unsure = names.index("unsure")
    assert unsure == len(names) - 1, "class order changed"
    names = names[:unsure]

    with ThreadPoolExecutor(8) as pool:
        texts = pool.map(lambda s: fetch(f"labels/{s}.txt").read_text(), images)
        labels = {stem: [l for l in text.split("\n") if l.strip()] for stem, text in zip(images, texts)}
    # Dropping only the "unsure" boxes would teach the model those objects are background.
    stems = [s for s, rows in labels.items() if all(int(r.split()[0]) != unsure for r in rows)]
    splits = split_by_session(stems, labels)

    shutil.rmtree(OUT, ignore_errors=True)
    for split in ("train", "val", "test"):
        (OUT / split / "images").mkdir(parents=True)
        (OUT / split / "labels").mkdir(parents=True)

    def prepare(stem):
        split = splits[stem]
        source = fetch(f"images/{images[stem]}")
        with Image.open(source) as photo:
            photo = ImageOps.exif_transpose(photo).convert("RGB")
            photo.thumbnail((MAX_SIDE, MAX_SIDE))
            photo.save(OUT / split / "images" / f"{stem}.jpg", quality=90)
        source.unlink()
        (OUT / split / "labels" / f"{stem}.txt").write_text("\n".join(labels[stem]))

    with ThreadPoolExecutor(4) as pool:
        for count, _ in enumerate(pool.map(prepare, stems), 1):
            if count % 100 == 0:
                print(f"{count}/{len(stems)} photos", flush=True)
    shutil.rmtree(TEMP)

    config = {"path": OUT.as_posix(), "train": "train/images", "val": "val/images",
              "test": "test/images", "names": names}
    (DATA / "ewaste.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    for split in ("train", "val", "test"):
        counts = [0] * len(names)
        for stem in stems:
            if splits[stem] == split:
                for row in labels[stem]:
                    counts[int(row.split()[0])] += 1
        print(split, sum(splits[s] == split for s in stems), "photos,", dict(zip(names, counts)))


if __name__ == "__main__":
    main()
