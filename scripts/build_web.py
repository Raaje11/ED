"""Build the static (Vercel) version of the app in web/ from the Flask project.

Exports models/mobilenetv3_ewaste.pt to a single self-contained ONNX file so
inference runs completely in the visitor's browser via ONNX Runtime Web.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch
from jinja2 import Environment, FileSystemLoader
from torchvision import models

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
ORT_SCRIPT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.webgpu.min.js"

sys.path.insert(0, str(ROOT))
from detector import (  # noqa: E402
    CLASSIFIER_METRICS,
    CLASSIFIER_PATH,
    NON_EWASTE_NOTES,
    guidance,
    pretty_label,
)


def export_onnx(ckpt: dict, target: Path) -> None:
    classes = list(ckpt["classes"])
    img_size = int(ckpt.get("img_size", 224))
    model = models.mobilenet_v3_large(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = torch.nn.Linear(in_features, len(classes))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    dummy = torch.randn(1, 3, img_size, img_size)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        dummy,
        str(target),
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["logits"],
        dynamo=False,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true", help="re-export mobilenetv3_ewaste.pt to ONNX")
    args = parser.parse_args()

    if not CLASSIFIER_PATH.exists():
        sys.exit(f"Missing {CLASSIFIER_PATH}. Train the model first.")

    ckpt = torch.load(CLASSIFIER_PATH, map_location="cpu", weights_only=False)
    classes = list(ckpt["classes"])
    ewaste_classes = list(ckpt["ewaste_classes"])
    non_ewaste_classes = list(ckpt["non_ewaste_classes"])
    ewaste_set = set(ewaste_classes)

    # Remove stale YOLO ONNX if present so Vercel deploy stays lean.
    stale_yolo = WEB / "model" / "ewaste.onnx"
    if stale_yolo.exists():
        stale_yolo.unlink()

    target = WEB / "model" / "mobilenetv3_ewaste.onnx"
    if args.export or not target.exists():
        print(f"Exporting {CLASSIFIER_PATH.name} -> {target} ...", flush=True)
        export_onnx(ckpt, target)

    model_size_mb = round(target.stat().st_size / 1e6, 1)

    class_entries = []
    for raw in classes:
        is_ew = raw in ewaste_set
        if is_ew:
            info = guidance(raw)
        else:
            info = {
                "category": "Non-electronic waste",
                "hazard": "Low",
                "advice": NON_EWASTE_NOTES.get(
                    raw.lower(),
                    "Dispose of this material through standard municipal waste or recycling.",
                ),
            }
        class_entries.append({
            "label": pretty_label(raw),
            "raw_label": raw,
            "is_ewaste": is_ew,
            **info,
        })

    (WEB / "model" / "info.json").write_text(
        json.dumps({"classes": class_entries}, indent=2), encoding="utf-8"
    )

    metrics = json.loads(CLASSIFIER_METRICS.read_text(encoding="utf-8")) if CLASSIFIER_METRICS.exists() else None
    env = Environment(loader=FileSystemLoader(ROOT / "templates"), autoescape=True)
    env.globals["url_for"] = lambda _, filename: filename
    page = env.get_template("index.html").render(
        ewaste_classes=[pretty_label(c) for c in ewaste_classes],
        non_ewaste_classes=[pretty_label(c) for c in non_ewaste_classes],
        metrics=metrics,
        model_size_mb=model_size_mb,
    )
    page = page.replace(
        '<script src="app.js">',
        f'<script src="{ORT_SCRIPT}"></script>\n  <script src="app.js">',
    )
    page = page.replace(
        "PyTorch · 224x224 RGB",
        "ONNX Web · 224x224 RGB",
    )
    (WEB / "index.html").write_text(page, encoding="utf-8")
    shutil.copy(ROOT / "static" / "style.css", WEB / "style.css")

    # Swap Flask /api/detect fetch with in-browser ONNX inference.
    script = (ROOT / "static" / "app.js").read_text(encoding="utf-8")
    old_block = """  const form = new FormData();
  form.append("image", currentFile, currentFile.name || "image.jpg");
  form.append("conf", ($("conf").value / 100).toFixed(2));

  try {
    const response = await fetch("/api/detect", { method: "POST", body: form });
    const data = await response.json();"""
    new_block = """  try {
    const data = await classifyInBrowser(currentFile, Number($("conf").value) / 100);"""
    assert old_block in script, "Expected fetch block not found in static/app.js"
    script = script.replace(old_block, new_block, 1)

    inference = (ROOT / "scripts" / "web_inference.js").read_text(encoding="utf-8")
    (WEB / "app.js").write_text(inference + "\n" + script, encoding="utf-8")
    print(f"Built static Vercel app in {WEB} (ONNX: {model_size_mb} MB)", flush=True)


if __name__ == "__main__":
    main()
