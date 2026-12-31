"""Train on a Colab GPU from this PC, then bring the model back.

Needs: a dataset prepared (data/ewaste.yaml), and the Colab CLI signed in.
The dataset is uploaded from this PC, so the Hugging Face token never leaves it.
"""
import argparse
import os
import subprocess
import sys
import time
import zipfile
from importlib.metadata import version
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
WORK = DATA / "colab"
COLAB = ROOT / ".colab-venv" / ("Scripts/colab.exe" if os.name == "nt" else "bin/colab")
SESSION = "ewaste"
PART_BYTES = 8 * 1024 * 1024  # the CLI sends each file in one request

# Runs on the Colab VM.
BOOTSTRAP = """
import subprocess, sys, zipfile
from pathlib import Path
import yaml

job = Path('/content/job')
whole = Path('/content/job.zip')
with whole.open('wb') as out:
    for i in range({parts}):
        out.write(Path(f'/content/part{{i:03}}').read_bytes())
zipfile.ZipFile(whole).extractall(job)

config = job / 'data' / 'ewaste.yaml'
settings = yaml.safe_load(config.read_text())
settings['path'] = str(job / 'data' / 'raw')
config.write_text(yaml.safe_dump(settings, sort_keys=False))

def run(*command):
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               encoding='utf-8', errors='replace')
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise RuntimeError(f'Command failed with exit code {{process.returncode}}')

run(sys.executable, '-m', 'pip', 'install', '-q', 'ultralytics=={ultralytics}', 'huggingface_hub')
run(sys.executable, str(job / 'scripts' / 'train.py'),
    '--epochs', '{epochs}', '--batch', '{batch}', '--model', '{model}')
"""


def colab(*args, check=True):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    print(">> colab", " ".join(map(str, args)), flush=True)
    return subprocess.run([str(COLAB), *map(str, args)], env=env, check=check)


def upload(part, attempts=5):
    """Large uploads sometimes lose the connection, so try each part again."""
    for attempt in range(1, attempts + 1):
        result = colab("upload", "-s", SESSION, part, f"content/{part.name}", check=attempt == attempts)
        if result.returncode == 0:
            return
        time.sleep(5 * attempt)


def pack():
    """Zip the data and training script, split into upload-sized parts."""
    config = DATA / "ewaste.yaml"
    if not config.exists():
        sys.exit("data/ewaste.yaml is missing. Run scripts/prepare_open_data.py first.")
    raw = Path(yaml.safe_load(config.read_text(encoding="utf-8"))["path"])
    WORK.mkdir(parents=True, exist_ok=True)
    for old in WORK.glob("part*"):
        old.unlink()
    archive = WORK / "job.zip"
    with zipfile.ZipFile(archive, "w") as bundle:  # JPEGs do not compress further
        bundle.write(config, "data/ewaste.yaml")
        bundle.write(ROOT / "scripts" / "train.py", "scripts/train.py")
        for split in ("train", "val", "test"):
            for folder in ("images", "labels"):
                for file in sorted((raw / split / folder).glob("*")):
                    if file.suffix != ".cache":
                        bundle.write(file, f"data/raw/{split}/{folder}/{file.name}")
    parts = []
    with archive.open("rb") as source:
        while chunk := source.read(PART_BYTES):
            part = WORK / f"part{len(parts):03}"
            part.write_bytes(chunk)
            parts.append(part)
    archive.unlink()
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--model", default="yolov8s.pt")
    args = parser.parse_args()

    parts = pack()
    bootstrap = WORK / "bootstrap.py"
    bootstrap.write_text(BOOTSTRAP.format(parts=len(parts), ultralytics=version("ultralytics"),
                                          epochs=args.epochs, batch=args.batch, model=args.model),
                         encoding="utf-8")

    colab("new", "-s", SESSION, "--gpu", args.gpu)
    keep = False
    try:
        for part in parts:
            upload(part)
        colab("exec", "-s", SESSION, "-f", bootstrap, "--timeout", "0")
        keep = True  # training finished: do not discard the VM until the model is here
        MODELS.mkdir(exist_ok=True)
        for name in ("metrics.json", "ewaste.pt"):
            temporary = MODELS / f"{name}.download"
            colab("download", "-s", SESSION, f"content/job/models/{name}", temporary)
            temporary.replace(MODELS / name)
        keep = False
    finally:
        if keep:
            print(f"\nDownload failed. The VM is still running so the model is not lost.\n"
                  f"Retry: colab download -s {SESSION} content/job/models/ewaste.pt models\\ewaste.pt\n"
                  f"Then:  colab stop -s {SESSION}")
        else:
            colab("stop", "-s", SESSION, check=False)
    print("\nDone. Restart app.py to use the trained model.")


if __name__ == "__main__":
    main()
