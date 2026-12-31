"""E-WasteGuard AI web server. Run: python app.py"""
import time
from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps

from detector import Detector, pretty_label

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
detector = Detector()


@app.get("/")
def index():
    return render_template(
        "index.html",
        ewaste_classes=[pretty_label(c) for c in detector.ewaste_classes],
        non_ewaste_classes=[pretty_label(c) for c in detector.non_ewaste_classes],
        metrics=detector.metrics(),
        model_size_mb=detector.model_size_mb,
    )


@app.post("/api/detect")
def detect():
    file = request.files.get("image")
    if file is None or not file.filename:
        return jsonify(
            verdict="REJECTED",
            reason_code="NO_IMAGE",
            reason="No image file was provided. Upload a JPEG, PNG, or WebP photo.",
        ), 400
    try:
        threshold = min(max(float(request.form.get("conf", 0.50)), 0.15), 0.95)
    except ValueError:
        return jsonify(
            verdict="REJECTED",
            reason_code="INVALID_THRESHOLD",
            reason="Confidence threshold must be a valid number.",
        ), 400
    try:
        image = ImageOps.exif_transpose(Image.open(file.stream)).convert("RGB")
    except (OSError, ValueError, Image.DecompressionBombError):
        return jsonify(
            verdict="REJECTED",
            reason_code="UNREADABLE_IMAGE",
            reason="The uploaded file could not be decoded as a valid image.",
        ), 400

    if image.width < 32 or image.height < 32:
        return jsonify(
            verdict="REJECTED",
            reason_code="IMAGE_TOO_SMALL",
            reason=f"Image resolution ({image.width}x{image.height}px) is too small to inspect reliably.",
        ), 400

    t0 = time.perf_counter()
    result = detector.classify(image, threshold=threshold)
    result["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    result["width"] = image.width
    result["height"] = image.height
    return jsonify(result)


@app.errorhandler(413)
def too_large(_):
    return jsonify(
        verdict="REJECTED",
        reason_code="FILE_TOO_LARGE",
        reason="Image exceeds the 10 MB upload limit.",
    ), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
