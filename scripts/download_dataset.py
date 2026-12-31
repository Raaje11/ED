"""Download the gated E-Waste dataset and write data/ewaste.yaml.

Needs: access approved on the dataset page, then `hf auth login`.
"""
import sys
from pathlib import Path

import yaml
from huggingface_hub import snapshot_download
from huggingface_hub.errors import HfHubHTTPError

REPO = "akhil2808/YoloDataset"
DATA = Path(__file__).resolve().parent.parent / "data"
RAW = DATA / "raw"
SPLITS = ("train", "val", "test")


def main():
    try:
        # The repo also holds unrelated YOLACT source code, which is skipped.
        snapshot_download(REPO, repo_type="dataset", local_dir=RAW,
                          allow_patterns=["data.yaml"] + [f"{s}/*" for s in SPLITS])
    except HfHubHTTPError as error:
        code = getattr(error.response, "status_code", None)
        if code not in (401, 403):
            raise
        sys.exit(f"Access denied ({code}).\n"
                 f"1. Request access at https://huggingface.co/datasets/{REPO}\n"
                 "2. Wait for the author to approve it.\n"
                 "3. Run: .venv\\Scripts\\hf auth login")

    names = yaml.safe_load((RAW / "data.yaml").read_text(encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[i] for i in sorted(names)]
    config = {"path": RAW.as_posix(), **{s: f"{s}/images" for s in SPLITS}, "names": names}
    (DATA / "ewaste.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")

    # Check the labels before spending time on training.
    counts = [0] * len(names)
    for split in SPLITS:
        images = list((RAW / split / "images").glob("*"))
        missing = 0
        for image in images:
            label = RAW / split / "labels" / f"{image.stem}.txt"
            if not label.exists():
                missing += 1
                continue
            for line in label.read_text().split("\n"):
                if line.strip():
                    index = int(line.split()[0])
                    if not 0 <= index < len(names):
                        sys.exit(f"{label}: class {index} is not listed in data.yaml")
                    counts[index] += 1
        print(f"{split}: {len(images)} images, {missing} without labels")
    print("\nBoxes per class:")
    for name, count in zip(names, counts):
        print(f"  {name}: {count}")


if __name__ == "__main__":
    main()
