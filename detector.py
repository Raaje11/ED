"""MobileNetV3-Large e-waste classifier, verdict logic, and disposal guidance."""
import json
import threading
from pathlib import Path

import torch
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
CLASSIFIER_PATH = MODELS / "mobilenetv3_ewaste.pt"
CLASSIFIER_METRICS = MODELS / "mobilenetv3_metrics.json"

# (keywords found in a class name, category, hazard level, advice). First match wins.
GUIDE = [
    (("batter", "cell-li", "lithium"), "Battery", "High",
     "Can catch fire if crushed or punctured. Tape the terminals and hand it to a battery collection point."),
    (("pcb", "circuit", "board", "arduino", "raspberry"), "Circuit board", "Medium",
     "Contains recoverable copper and precious metals, plus possible lead. Send to an authorised e-waste recycler."),
    (("lcd", "display", "screen", "monitor", "tv", "crt"), "Display", "High",
     "Some displays contain mercury or leaded glass. Do not break it; use a certified recycler."),
    (("capacitor",), "Capacitor", "Medium",
     "Large capacitors can hold charge. Do not short or open them; recycle with circuit boards."),
    (("resistor", "regulator", "transistor", "diode", "ic", "chip", "led"), "Electronic component", "Low",
     "Collect small parts together and give them to an e-waste recycler."),
    (("sensor", "iot", "module"), "Sensor / module", "Low",
     "Reuse if it still works, otherwise recycle as e-waste."),
    (("fridge", "refrigerator", "ac", "compressor"), "Cooling equipment", "High",
     "May hold refrigerant gas and oil. Do not cut pipes; have a certified recycler remove them."),
    (("computer",), "Computer", "Medium",
     "Wipe or remove the drives first, then use a take-back programme or authorised recycler."),
    (("phone", "mobile", "laptop", "tablet"), "Personal device", "High",
     "Wipe your data first. It has a lithium battery, so use a take-back programme or authorised recycler."),
    (("keyboard", "mouse", "remote", "cable", "wire", "charger"), "Accessory", "Low",
     "Donate if it works, otherwise drop it at an e-waste bin. Remove any batteries."),
    (("microwave", "oven", "toaster", "drier", "clock", "appliance"), "Appliance", "Medium",
     "Do not dismantle. Arrange pickup through a manufacturer take-back or authorised recycler."),
]
FALLBACK = ("E-waste item", "Unknown", "Keep it out of household waste and take it to an authorised e-waste recycler.")

NON_EWASTE_NOTES = {
    "cardboard": "Place clean, flattened cardboard in standard paper/cardboard recycling.",
    "glass": "Rinse and place glass items in regular glass recycling.",
    "metal": "Household cans and scrap metal belong in standard metal recycling, not e-waste.",
    "paper": "Dispose of paper in regular paper recycling.",
    "plastic": "Sort into household plastic recycling according to local guidelines.",
    "trash": "Dispose of general non-recyclable waste in regular municipal trash.",
}


def guidance(name: str) -> dict:
    words = name.lower().replace("_", " ").replace("-", " ")
    tokens = words.split()
    for keys, category, hazard, advice in GUIDE:
        if any((k in tokens or k + "s" in tokens) if len(k) <= 3 else k in words for k in keys):
            return {"category": category, "hazard": hazard, "advice": advice}
    category, hazard, advice = FALLBACK
    return {"category": category, "hazard": hazard, "advice": advice}


def pretty_label(name: str) -> str:
    clean = name.replace("_", " ")
    return clean if any(ch.isupper() for ch in clean) else clean.title()


class Detector:
    def __init__(self, checkpoint_path: Path = CLASSIFIER_PATH):
        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"Trained classifier not found at {checkpoint_path}. "
                "Run scripts/colab_train_mobilenetv3.py first."
            )
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        self.classes: list[str] = list(ckpt["classes"])
        self.ewaste_classes: list[str] = list(ckpt["ewaste_classes"])
        self.non_ewaste_classes: list[str] = list(ckpt["non_ewaste_classes"])
        self.ewaste_set: set[str] = set(self.ewaste_classes)
        self.img_size: int = int(ckpt.get("img_size", 224))
        self.model_size_mb: float = round(checkpoint_path.stat().st_size / 1e6, 1)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = models.mobilenet_v3_large(weights=None)
        in_features = self.model.classifier[-1].in_features
        self.model.classifier[-1] = torch.nn.Linear(in_features, len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()

        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        self.lock = threading.Lock()

    def metrics(self) -> dict | None:
        if not CLASSIFIER_METRICS.exists():
            return None
        return json.loads(CLASSIFIER_METRICS.read_text(encoding="utf-8"))

    def classify(self, image, threshold: float = 0.50) -> dict:
        tensor = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        with self.lock, torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1)[0].cpu()

        top_vals, top_idxs = torch.topk(probs, k=min(4, len(self.classes)))
        top_predictions = []
        for prob, idx in zip(top_vals.tolist(), top_idxs.tolist()):
            name = self.classes[idx]
            top_predictions.append({
                "label": pretty_label(name),
                "raw_label": name,
                "confidence": round(prob, 4),
                "is_ewaste": name in self.ewaste_set,
            })

        best = top_predictions[0]
        ewaste_prob = round(sum(probs[i].item() for i, c in enumerate(self.classes) if c in self.ewaste_set), 4)
        conf_pct = f"{best['confidence'] * 100:.1f}%"
        thresh_pct = f"{threshold * 100:.0f}%"

        if best["confidence"] < threshold:
            return {
                "verdict": "REJECTED",
                "reason_code": "LOW_CONFIDENCE",
                "reason": (
                    f"Low classification confidence ({conf_pct}, below the {thresh_pct} acceptance threshold). "
                    f"Closest match was {best['label']}, but the photo may be blurry, poorly lit, "
                    "or show an unsupported item."
                ),
                "label": best["label"],
                "confidence": best["confidence"],
                "ewaste_probability": ewaste_prob,
                "is_ewaste": False,
                "category": "Uncertain",
                "hazard": "Unknown",
                "advice": "Retake a clear, well-lit photo centered on a single electronic device.",
                "threshold": threshold,
                "top_predictions": top_predictions,
            }

        if best["is_ewaste"]:
            info = guidance(best["raw_label"])
            return {
                "verdict": "ACCEPTED",
                "reason_code": "EWASTE_DETECTED",
                "reason": (
                    f"Electronic waste verified: {best['label']} ({conf_pct} confidence). "
                    f"Classified under {info['category']} ({info['hazard']} hazard)."
                ),
                "label": best["label"],
                "confidence": best["confidence"],
                "ewaste_probability": ewaste_prob,
                "is_ewaste": True,
                **info,
                "threshold": threshold,
                "top_predictions": top_predictions,
            }

        non_note = NON_EWASTE_NOTES.get(
            best["raw_label"].lower(),
            "Dispose of this material through standard municipal waste or recycling.",
        )
        return {
            "verdict": "REJECTED",
            "reason_code": "NON_EWASTE",
            "reason": (
                f"Non-electronic waste detected: {best['label']} ({conf_pct} confidence). "
                "This drop-off intake only accepts electronic waste."
            ),
            "label": best["label"],
            "confidence": best["confidence"],
            "ewaste_probability": ewaste_prob,
            "is_ewaste": False,
            "category": "Non-electronic waste",
            "hazard": "Low",
            "advice": non_note,
            "threshold": threshold,
            "top_predictions": top_predictions,
        }
