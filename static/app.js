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

  const form = new FormData();
  form.append("image", currentFile, currentFile.name || "image.jpg");
  form.append("conf", ($("conf").value / 100).toFixed(2));

  try {
    const response = await fetch("/api/detect", { method: "POST", body: form });
    const data = await response.json();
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
