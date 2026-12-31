# E-WasteGuard AI

Electronic Waste Detection and Classification System.

**Team:** 1KS25IC400, 1KS25IC401, 1KS24IC33

## Run the web app

```powershell
cd D:\edetector
.venv\Scripts\python app.py
```

Open http://127.0.0.1:5000. Until `models\ewaste.pt` exists, the app runs in demo mode with the
general pretrained YOLOv8n model.

## Model and results

YOLOv8s fine-tuned for 80 epochs on a Colab T4, using GIZ Data Lab's e-waste photos (736 used).
Test split (110 photos): precision 61%, recall 48%, mAP@0.5 54%.

| Class | mAP@0.5 |
|---|---|
| Microwave | 0.86 |
| Fridges | 0.76 |
| ACs | 0.71 |
| TV | 0.69 |
| Computers | 0.58 |
| Laptops | 0.14 |
| Compressors | 0.10 |

Limits: some objects in the photos are not labelled, all photos come from Ghana scrapyards, and some are
near-duplicates, so real-world accuracy may be lower. Batteries and circuit boards are not detected.

## Host on Vercel

`web/` is a static version of the app: the model runs in the visitor's browser, so there is no Python server
and photos are not uploaded anywhere.

```powershell
cd D:\edetector\web
npx vercel login
npx vercel --prod
```

After retraining, rebuild it with `.venv\Scripts\python scripts\build_web.py --export` (needs
`pip install onnx onnxslim`), then deploy again. Edit `scripts/web_inference.js`, `templates/` or `static/`,
not the generated files in `web/`.

## Retrain

```powershell
.venv\Scripts\python scripts\prepare_open_data.py   # download and split the photos, no login needed
.colab-venv\Scripts\colab sessions                  # sign in to Colab if asked
.venv\Scripts\python scripts\colab_train.py --epochs 80
```

To train on this PC instead, run `.venv\Scripts\python scripts\train.py` (use `--batch 2` if the GPU
runs out of memory). Google supports the Colab CLI on Linux and macOS only; it worked here on Windows.
If a run is interrupted, check `.colab-venv\Scripts\colab sessions`, because the VM may still be running.

The originally planned dataset, `akhil2808/YoloDataset`, needs the author's approval. With access,
`scripts\download_dataset.py` prepares it for the same training scripts.

## How it works

Image (upload or camera) → Flask `/api/detect` → YOLOv8 → boxes, class, confidence →
category, hazard level and disposal advice.

| File | Purpose |
|---|---|
| `app.py` | Web server and API |
| `detector.py` | Model and disposal guidance |
| `templates/`, `static/` | Web page |
| `scripts/` | Dataset download and training |

Training results and plots are saved in `runs\ewaste`; test scores in `models\metrics.json`.

## Credits

- Model: [Ultralytics YOLOv8](https://huggingface.co/Ultralytics/YOLOv8), AGPL-3.0.
- Dataset: [GIZ/e-waste-dataset-yolo-labels](https://huggingface.co/datasets/GIZ/e-waste-dataset-yolo-labels),
  GIZ Data Lab, CC BY 4.0. Photos were resized, the "unsure" class was removed and the data re-split.
