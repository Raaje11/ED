// MobileNetV3-Large inference in the browser (ONNX Runtime Web).
// scripts/build_web.py prepends this to web/app.js.
const IMG_SIZE = 224;
const RESIZE_SHORT = 256;
const MEAN = [0.485, 0.456, 0.406];
const STD = [0.229, 0.224, 0.225];
const ORT_DIST = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";
let loading = null;
let queue = Promise.resolve();

async function loadClassifier() {
  ort.env.wasm.wasmPaths = ORT_DIST;
  const [info, modelBuf] = await Promise.all(
    ["model/info.json", "model/mobilenetv3_ewaste.onnx"].map(async (url) => {
      const response = await fetch(url);
      if (!response.ok) throw new Error("Could not load the model. Reload the page to try again.");
      return url.endsWith(".json") ? response.json() : response.arrayBuffer();
    })
  );
  let session;
  try {
    if (!navigator.gpu) throw new Error("no WebGPU");
    session = await ort.InferenceSession.create(modelBuf, { executionProviders: ["webgpu"] });
  } catch {
    session = await ort.InferenceSession.create(modelBuf, { executionProviders: ["wasm"] });
  }
  return { session, classes: info.classes };
}

function getClassifier() {
  loading ??= loadClassifier().catch((err) => {
    loading = null;
    throw err;
  });
  return loading;
}

// Match torchvision Resize(256) + CenterCrop(224) + ImageNet Normalize.
function preprocess(bitmap) {
  const scale = RESIZE_SHORT / Math.min(bitmap.width, bitmap.height);
  const rw = Math.max(IMG_SIZE, Math.round(bitmap.width * scale));
  const rh = Math.max(IMG_SIZE, Math.round(bitmap.height * scale));
  const sx = Math.floor((rw - IMG_SIZE) / 2);
  const sy = Math.floor((rh - IMG_SIZE) / 2);

  const canvas = document.createElement("canvas");
  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  ctx.drawImage(bitmap, -sx, -sy, rw, rh);
  const pixels = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE).data;

  const area = IMG_SIZE * IMG_SIZE;
  const tensor = new Float32Array(3 * area);
  for (let i = 0; i < area; i++) {
    const r = pixels[i * 4] / 255;
    const g = pixels[i * 4 + 1] / 255;
    const b = pixels[i * 4 + 2] / 255;
    tensor[i] = (r - MEAN[0]) / STD[0];
    tensor[area + i] = (g - MEAN[1]) / STD[1];
    tensor[2 * area + i] = (b - MEAN[2]) / STD[2];
  }
  return tensor;
}

function softmax(logits) {
  let maxVal = -Infinity;
  for (let i = 0; i < logits.length; i++) {
    if (logits[i] > maxVal) maxVal = logits[i];
  }
  const exps = new Float32Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const e = Math.exp(logits[i] - maxVal);
    exps[i] = e;
    sum += e;
  }
  for (let i = 0; i < logits.length; i++) exps[i] /= sum;
  return exps;
}

async function classifyInBrowser(blob, threshold) {
  if (!loading) {
    document.getElementById("status").textContent = "LOADING MODEL (17 MB, FIRST TIME ONLY)...";
  }
  const { session, classes } = await getClassifier();

  let bitmap;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    return {
      verdict: "REJECTED",
      reason_code: "UNREADABLE_IMAGE",
      reason: "The uploaded file could not be decoded as a valid image.",
    };
  }
  if (bitmap.width < 32 || bitmap.height < 32) {
    return {
      verdict: "REJECTED",
      reason_code: "IMAGE_TOO_SMALL",
      reason: `Image resolution (${bitmap.width}x${bitmap.height}px) is too small to inspect reliably.`,
    };
  }

  const t0 = performance.now();
  const input = preprocess(bitmap);
  const run = queue.then(() =>
    session.run({
      [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, IMG_SIZE, IMG_SIZE]),
    })
  );
  queue = run.catch(() => {});
  const output = (await run)[session.outputNames[0]];
  const probs = softmax(output.data);
  const latencyMs = Math.round((performance.now() - t0) * 10) / 10;

  const ranked = classes
    .map((meta, idx) => ({ ...meta, confidence: Math.round(probs[idx] * 10000) / 10000 }))
    .sort((a, b) => b.confidence - a.confidence);

  const topPredictions = ranked.slice(0, 4).map((p) => ({
    label: p.label,
    raw_label: p.raw_label,
    confidence: p.confidence,
    is_ewaste: p.is_ewaste,
  }));

  let ewasteProb = 0;
  for (let i = 0; i < classes.length; i++) {
    if (classes[i].is_ewaste) ewasteProb += probs[i];
  }
  ewasteProb = Math.round(ewasteProb * 10000) / 10000;

  const best = ranked[0];
  const confPct = `${(best.confidence * 100).toFixed(1)}%`;
  const threshPct = `${Math.round(threshold * 100)}%`;

  if (best.confidence < threshold) {
    return {
      verdict: "REJECTED",
      reason_code: "LOW_CONFIDENCE",
      reason:
        `Low classification confidence (${confPct}, below the ${threshPct} acceptance threshold). ` +
        `Closest match was ${best.label}, but the photo may be blurry, poorly lit, or show an unsupported item.`,
      label: best.label,
      confidence: best.confidence,
      ewaste_probability: ewasteProb,
      is_ewaste: false,
      category: "Uncertain",
      hazard: "Unknown",
      advice: "Retake a clear, well-lit photo centered on a single electronic device.",
      threshold,
      top_predictions: topPredictions,
      latency_ms: latencyMs,
      width: bitmap.width,
      height: bitmap.height,
    };
  }

  if (best.is_ewaste) {
    return {
      verdict: "ACCEPTED",
      reason_code: "EWASTE_DETECTED",
      reason:
        `Electronic waste verified: ${best.label} (${confPct} confidence). ` +
        `Classified under ${best.category} (${best.hazard} hazard).`,
      label: best.label,
      confidence: best.confidence,
      ewaste_probability: ewasteProb,
      is_ewaste: true,
      category: best.category,
      hazard: best.hazard,
      advice: best.advice,
      threshold,
      top_predictions: topPredictions,
      latency_ms: latencyMs,
      width: bitmap.width,
      height: bitmap.height,
    };
  }

  return {
    verdict: "REJECTED",
    reason_code: "NON_EWASTE",
    reason:
      `Non-electronic waste detected: ${best.label} (${confPct} confidence). ` +
      "This drop-off intake only accepts electronic waste.",
    label: best.label,
    confidence: best.confidence,
    ewaste_probability: ewasteProb,
    is_ewaste: false,
    category: "Non-electronic waste",
    hazard: "Low",
    advice: best.advice,
    threshold,
    top_predictions: topPredictions,
    latency_ms: latencyMs,
    width: bitmap.width,
    height: bitmap.height,
  };
}

// Preload the model in the background when the page opens.
getClassifier().catch(() => {});

const $ = (id) => document.getElementById(id);
const video = $("video");
let currentFile = null;
let previewUrl = null;
let stream = null;
let latestReq = 0;

function showPreview(file) {
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  $("preview").src = previewUrl;
  const sizeKb = Math.max(1, Math.round(file.size / 1024));
  $("fileInfo").textContent = `${file.name || "capture.jpg"} · ${sizeKb} KB`;
  $("previewWrap").hidden = false;
}

function renderResult(data) {
  $("emptyState").hidden = true;
  $("resultView").hidden = false;

  const accepted = data.verdict === "ACCEPTED";
  const card = $("verdictCard");
  card.className = `verdict-card ${accepted ? "accepted" : "rejected"}`;
  $("verdictBadge").textContent = data.verdict || "REJECTED";
  $("reasonCode").textContent = data.reason_code || "UNKNOWN";
  $("predLabel").textContent = data.label || (accepted ? "Electronic Waste" : "Not Accepted");
  $("predConf").textContent =
    typeof data.confidence === "number" ? `${(data.confidence * 100).toFixed(1)}%` : "—";
  $("reasonText").textContent = data.reason || "Unable to verify image.";

  $("statCategory").textContent = data.category || "—";
  const hazardEl = $("statHazard");
  hazardEl.textContent = data.hazard || "—";
  hazardEl.className = data.hazard ? `hazard-${data.hazard}` : "";
  $("statEwaste").textContent =
    typeof data.ewaste_probability === "number"
      ? `${(data.ewaste_probability * 100).toFixed(1)}%`
      : "—";

  $("adviceText").textContent =
    data.advice || "Upload a clear image of a single electronic device.";

  if (typeof data.latency_ms === "number") {
    $("latency").textContent = `${data.latency_ms} ms · ${data.width}x${data.height}`;
  } else {
    $("latency").textContent = "REJECTED";
  }

  const probs = Array.isArray(data.top_predictions) ? data.top_predictions : [];
  $("probsWrap").hidden = probs.length === 0;
  $("probsList").replaceChildren(
    ...probs.map((p) => {
      const pct = (p.confidence * 100).toFixed(1);
      const row = document.createElement("div");
      row.className = "prob-row";

      const meta = document.createElement("div");
      meta.className = "prob-meta";

      const left = document.createElement("span");
      left.className = "prob-left";
      left.textContent = p.label;

      const tag = document.createElement("span");
      tag.className = `mini-tag mono ${p.is_ewaste ? "ewaste" : "non-ewaste"}`;
      tag.textContent = p.is_ewaste ? "E-WASTE" : "NON-E-WASTE";
      left.append(tag);

      const right = document.createElement("span");
      right.className = "mono";
      right.textContent = `${pct}%`;

      meta.append(left, right);

      const track = document.createElement("div");
      track.className = "bar-track";
      const fill = document.createElement("div");
      fill.className = `bar-fill ${p.is_ewaste ? "ewaste" : "non-ewaste"}`;
      fill.style.width = `${Math.min(100, Math.max(1, p.confidence * 100))}%`;
      track.append(fill);

      row.append(meta, track);
      return row;
    })
  );
}

async function analyse() {
  if (!currentFile) return;
  const id = ++latestReq;
  $("status").textContent = "RUNNING INFERENCE...";
  $("latency").textContent = "ANALYSING";

  try {
    const data = await classifyInBrowser(currentFile, Number($("conf").value) / 100);
    if (id !== latestReq) return;
    renderResult(data);
    $("status").textContent = "";
  } catch (error) {
    if (id !== latestReq) return;
    $("status").textContent = error.message || "Request failed. Check if the server is running.";
    $("latency").textContent = "ERROR";
  }
}

function useFile(file) {
  if (!file) return;
  currentFile = file;
  showPreview(file);
  analyse();
}

function closeCamera() {
  stream?.getTracks().forEach((t) => t.stop());
  stream = null;
  $("live").hidden = true;
}

$("file").addEventListener("change", (e) => {
  useFile(e.target.files[0]);
  e.target.value = "";
});

$("conf").addEventListener("input", (e) => {
  $("confOut").textContent = `${e.target.value}%`;
});
$("conf").addEventListener("change", analyse);

$("resetBtn").addEventListener("click", () => {
  currentFile = null;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = null;
  $("previewWrap").hidden = true;
  $("resultView").hidden = true;
  $("emptyState").hidden = false;
  $("latency").textContent = "IDLE";
  $("status").textContent = "";
});

const drop = $("drop");
drop.addEventListener("dragover", (e) => {
  e.preventDefault();
  drop.classList.add("over");
});
drop.addEventListener("dragleave", () => drop.classList.remove("over"));
drop.addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  useFile(e.dataTransfer.files[0]);
});

$("camera").addEventListener("click", async () => {
  if (stream) return;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    video.srcObject = stream;
    $("live").hidden = false;
  } catch {
    $("status").textContent = "Camera unavailable. Check browser permissions.";
  }
});

$("stop").addEventListener("click", closeCamera);

$("snap").addEventListener("click", () => {
  if (!video.videoWidth) return;
  const shot = document.createElement("canvas");
  shot.width = video.videoWidth;
  shot.height = video.videoHeight;
  shot.getContext("2d").drawImage(video, 0, 0);
  closeCamera();
  shot.toBlob((blob) => {
    if (blob) useFile(new File([blob], "camera-capture.jpg", { type: "image/jpeg" }));
  }, "image/jpeg", 0.92);
});
