"""Fine-tune YOLOv8 on the e-waste dataset, then score it on the test split."""
import argparse
import json
import shutil
from pathlib import Path

from huggingface_hub import hf_hub_download
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data" / "ewaste.yaml"))
    parser.add_argument("--model", default="yolov8s.pt", help="yolov8n.pt is faster")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=4, help="lower if the GPU runs out of memory")
    args = parser.parse_args()

    weights = hf_hub_download("Ultralytics/YOLOv8", args.model, local_dir=MODELS)
    # amp=False: mixed precision is known to give NaN losses on GTX 16xx cards.
    model = YOLO(weights)
    model.train(data=args.data, epochs=args.epochs, batch=args.batch, imgsz=640,
                patience=25, amp=False, workers=2, seed=42,
                project=str(ROOT / "runs"), name="ewaste")

    best = Path(model.trainer.best)
    shutil.copy(best, MODELS / "ewaste.pt")
    result = YOLO(best).val(data=args.data, split="test", batch=args.batch,
                            project=str(ROOT / "runs"), name="test")
    metrics = {"Precision": result.box.mp, "Recall": result.box.mr,
               "mAP@0.5": result.box.map50, "mAP@0.5:0.95": result.box.map}
    (MODELS / "metrics.json").write_text(json.dumps({k: float(v) for k, v in metrics.items()}, indent=2))
    print(f"\nSaved {MODELS / 'ewaste.pt'}. Restart app.py to use it.")


if __name__ == "__main__":
    main()
