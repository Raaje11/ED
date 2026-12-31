"""Fine-tune MobileNetV3-Large on a Google Colab T4 GPU and download the weights.

Needs: data/cls prepared (run scripts/prepare_cls_data.py) and Colab CLI signed in.
"""
import argparse
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "cls"
MODELS = ROOT / "models"
WORK = ROOT / "data" / "colab_cls"
COLAB = ROOT / ".colab-venv" / ("Scripts/colab.exe" if os.name == "nt" else "bin/colab")
SESSION = "ewaste-mnv3"
PART_BYTES = 8 * 1024 * 1024

BOOTSTRAP = """
import subprocess, sys, zipfile
from pathlib import Path

job = Path('/content/job_cls')
whole = Path('/content/job_cls.zip')
with whole.open('wb') as out:
    for i in range({parts}):
        out.write(Path(f'/content/clspart{{i:03}}').read_bytes())
zipfile.ZipFile(whole).extractall(job)

def run(*command):
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                               encoding='utf-8', errors='replace')
    for line in process.stdout:
        print(line, end='', flush=True)
    if process.wait():
        raise RuntimeError(f'Command failed with exit code {{process.returncode}}')

run(sys.executable, str(job / 'scripts' / 'train_mobilenetv3.py'),
    '--data', str(job / 'data' / 'cls'),
    '--epochs', '{epochs}',
    '--batch', '{batch}')
"""


def colab(*args, check=True):
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    print(">> colab", " ".join(map(str, args)), flush=True)
    return subprocess.run([str(COLAB), *map(str, args)], env=env, check=check)


def upload(part: Path, attempts=5):
    for attempt in range(1, attempts + 1):
        result = colab("upload", "-s", SESSION, part, f"content/{part.name}", check=attempt == attempts)
        if result.returncode == 0:
            return
        time.sleep(5 * attempt)


def pack() -> list[Path]:
    if not (DATA / "meta.json").exists():
        sys.exit("data/cls/meta.json is missing. Run scripts/prepare_cls_data.py first.")
    WORK.mkdir(parents=True, exist_ok=True)
    for old in WORK.glob("clspart*"):
        old.unlink()
    archive = WORK / "job_cls.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(ROOT / "scripts" / "train_mobilenetv3.py", "scripts/train_mobilenetv3.py")
        bundle.write(DATA / "meta.json", "data/cls/meta.json")
        for file in sorted(DATA.rglob("*.jpg")):
            rel = file.relative_to(ROOT).as_posix()
            bundle.write(file, rel)
    parts = []
    with archive.open("rb") as source:
        while chunk := source.read(PART_BYTES):
            part = WORK / f"clspart{len(parts):03}"
            part.write_bytes(chunk)
            parts.append(part)
    archive.unlink()
    return parts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", default="T4")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args()

    parts = pack()
    print(f"Packed dataset into {len(parts)} upload part(s).", flush=True)
    bootstrap = WORK / "bootstrap.py"
    bootstrap.write_text(
        BOOTSTRAP.format(parts=len(parts), epochs=args.epochs, batch=args.batch),
        encoding="utf-8",
    )

    colab("new", "-s", SESSION, "--gpu", args.gpu)
    keep = False
    try:
        for part in parts:
            upload(part)
        colab("exec", "-s", SESSION, "-f", bootstrap, "--timeout", "0")
        keep = True
        MODELS.mkdir(exist_ok=True)
        for name in ("mobilenetv3_metrics.json", "mobilenetv3_ewaste.pt"):
            temporary = MODELS / f"{name}.download"
            colab("download", "-s", SESSION, f"content/job_cls/models/{name}", temporary)
            temporary.replace(MODELS / name)
        keep = False
    finally:
        if keep:
            print(
                f"\nDownload failed. VM is still running:\n"
                f"Retry: {COLAB} download -s {SESSION} content/job_cls/models/mobilenetv3_ewaste.pt models\\mobilenetv3_ewaste.pt\n"
                f"Then:  {COLAB} stop -s {SESSION}"
            )
        else:
            colab("stop", "-s", SESSION, check=False)
    print("\nDone. MobileNetV3-Large model saved to models/mobilenetv3_ewaste.pt.")


if __name__ == "__main__":
    main()
