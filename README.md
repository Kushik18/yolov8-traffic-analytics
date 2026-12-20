# YOLOv8 Traffic Analytics

[![tests](https://github.com/Kushik18/yolov8-traffic-analytics/actions/workflows/ci.yml/badge.svg)](https://github.com/Kushik18/yolov8-traffic-analytics/actions/workflows/ci.yml)

Real-time people and vehicle counting from a webcam or video file: **YOLOv8s** detection, a centroid tracker written from scratch, line-crossing counts in each direction, alerts, recording, and a live Flask dashboard.

![YOLOv8s detections with tracker IDs drawn by this project's overlay](docs/detections.jpg)

*This project's overlay on the Ultralytics sample image `bus.jpg`: one bus and four people, each with a tracker ID and confidence.* The full project report is in [docs/report.pdf](docs/report.pdf).

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Dataset Details](#2-dataset-details)
3. [Model Architecture](#3-model-architecture)
4. [Training Details](#4-training-details)
5. [Performance Metrics](#5-performance-metrics)
6. [Deployment](#6-deployment)
7. [Challenges & Optimizations](#7-challenges--optimizations)
8. [Installation & Usage](#8-installation--usage)
9. [Project Structure](#9-project-structure)

---

## 1. Project Overview

### Problem Statement

Existing surveillance and traffic-monitoring setups require dedicated hardware (DVR/NVR systems) and proprietary software to extract object-level analytics. This project removes that dependency by providing a software-only, GPU-optional pipeline that can run on a standard workstation or edge device, delivering per-frame detection, cross-line zone counting, and threshold-based alerting in real time.

### Real-World Applications

| Domain | Use Case |
|---|---|
| Retail | People counting per store zone; queue detection |
| Traffic | Vehicle flow measurement on intersections |
| Security | Overcrowding alerts; perimeter monitoring |
| Smart Buildings | Occupancy tracking across floors |

### Why YOLOv8 Over Other Detectors

| detector | Reason Not Chosen |
|---|---|
| **Faster R-CNN** | Two-stage pipeline; ~5–10× slower at inference; not suitable for real-time |
| **SSD / MobileNet** | Lower mAP on COCO; weaker small-object recall |
| **YOLOv5** | YOLOv8 provides improved head design, better mAP, and native Python API |
| **YOLOv8 (chosen)** | Single-stage, anchor-free head; ~5ms inference on GPU; unified `ultralytics` API; supports tracking out-of-the-box |

YOLOv8 uses an **anchor-free** detection head which simplifies post-processing (no NMS over fixed anchor sets) and reduces hyperparameter sensitivity. The `ultralytics` library further abstracts device management and provides ONNX/TensorRT export paths for future deployment hardening.

---

## 2. Dataset Details

The system uses the **YOLOv8s weights pretrained on COCO** (80-class, 1.5 M images). No custom fine-tuning was performed for the current version; the system relies on the COCO pretrained model to detect the target classes.

| Property | Value |
|---|---|
| **Dataset** | MS COCO 2017 (pretrained weights) |
| **Total images** | ~118,000 train / 5,000 val |
| **Total classes** | 80 |
| **Classes used by this system** | `person`, `car`, `truck`, `bus`, `motorcycle`, `bicycle` (6 of 80) |
| **Train / Val / Test split** | 118k / 5k / 20k (COCO standard) |

### Data Augmentation (Applied During Pretraining)

The YOLOv8 training pipeline applies the following augmentations by default:

- **Mosaic augmentation** — 4-image mosaic tiling to increase context variety
- **MixUp** — label-preserving pixel blending between image pairs
- **Random HSV jitter** — hue (±0.015), saturation (±0.7), brightness (±0.4)
- **Random horizontal flip** (p = 0.5)
- **Scale / translate / shear** jitter within configurable ranges
- **Copy-paste** augmentation for small-object density increase

---

## 3. Model Architecture

### YOLO Version

**YOLOv8s** (`yolov8s.pt` — small variant, ~22 MB on disk).

### Backbone

YOLOv8 uses a **CSPDarknet** backbone variant (C2f blocks). Key properties:

- **C2f bottleneck blocks** replace C3 blocks from YOLOv5; provide richer gradient flow with fewer parameters.
- **Spatial Pyramid Pooling — Fast (SPPF)** appended at the final backbone stage for multi-scale receptive fields.
- Feature maps extracted at **P3 (stride 8), P4 (stride 16), and P5 (stride 32)** for small, medium, and large object detection.

### Neck

**PANet (Path Aggregation Network)** — bidirectional feature pyramid that merges top-down and bottom-up feature flows for improved localization.

### Detection Head

- **Anchor-free**, decoupled head (separate branches for classification and regression).
- Outputs bounding box coordinates in `xyxy` format via `box.xyxy`.
- Confidence score per box via `box.conf`.
- Class ID via `box.cls`.

### Pretrained or From Scratch

**Pretrained** on COCO. The model weights are loaded via the `ultralytics` library:

```python
from ultralytics import YOLO
model = YOLO('yolov8s.pt')  # Auto-downloads if not present
```

CUDA availability is detected at load time:

```python
import torch
if torch.cuda.is_available():
    # Model automatically moved to GPU
    print(torch.cuda.get_device_name(0))
```

### Key Hyperparameters (Inference)

| Parameter | Value | Source |
|---|---|---|
| Confidence threshold | `0.4` (default) | `config.py` |
| Confidence step (keyboard) | `0.05` | `config.py` |
| Confidence range (CLI) | `0.05 – 0.95` | `main.py` |
| NMS (handled by ultralytics) | Default IoU 0.7 | Ultralytics default |
| Track buffer (frames) | `30` | `config.py` |
| Max centroid distance | `100 px` | `detector.py` |

---

## 4. Training Details

No custom training: the project uses the COCO-pretrained `yolov8s.pt` from Ultralytics as is. Its own work is everything after the detector: tracking, counting, alerts, recording and streaming. Fine-tuning on local traffic footage is the obvious next step, because COCO's camera angles and vehicle types differ from Indian street traffic.

---

## 5. Performance Metrics

### Detector accuracy

Ultralytics reports **44.9 mAP@50:95** on COCO val2017 for YOLOv8s. That is their number, not one measured here; this repo has no labelled traffic footage to evaluate on.

### Inference latency (measured)

`yolov8s.pt`, 640 px input, on the Ultralytics sample image, 40 timed runs after 5 warm-up runs:

| Hardware | Median (pre + inference + post) | p90 | Throughput |
|---|---|---|---|
| Intel Core i5-12500H, CPU only, PyTorch 2.10 | **107 ms** | 112 ms | **9.4 fps** |

A CUDA build of PyTorch on a GPU is much faster; that was not measured here. The web stream adds a 33 ms frame interval (`time.sleep(0.033)` in `web_server.py`) and JPEG encoding at quality 80.

### Tests

```bash
pytest   # tracker ID assignment and hand-off, max-distance and class checks, line-crossing counts
```

The tracker and counter import no model, so the tests run without PyTorch. CI runs them on every push.

---

## 6. Deployment

### Web Application (Flask, MJPEG Streaming)

The system ships a **Flask web server** (`web_server.py`) that runs in a daemon thread alongside the detection loop.

**Architecture:**

```
Detection Loop (main thread)
    └─▶ update_frame()  ──▶  Frame buffer (thread-safe lock)
    └─▶ update_data()   ──▶  DashboardData (thread-safe lock)

Flask Server (daemon thread)
    └─▶ GET /           ──▶  Renders index.html (dashboard SPA)
    └─▶ GET /video_feed ──▶  MJPEG stream (multipart/x-mixed-replace)
    └─▶ GET /api/stats  ──▶  JSON: people, vehicles, fps, zone_in/out, alerts
    └─▶ GET /api/health ──▶  JSON: {status: "ok", timestamp: ISO8601}
```

**Thread safety:** Both `frame` and `DashboardData` objects are protected by `threading.Lock()` to prevent race conditions between the capture and HTTP serving threads.

**Start command:**

```bash
python main.py --web --web-port 5000
# Dashboard accessible at http://0.0.0.0:5000
```

### API Endpoints

| Method | Endpoint | Response | Description |
|---|---|---|---|
| `GET` | `/` | HTML | Renders the SPA dashboard |
| `GET` | `/video_feed` | `multipart/x-mixed-replace` | MJPEG live stream |
| `GET` | `/api/stats` | JSON | Real-time detection statistics |
| `GET` | `/api/health` | JSON | Server health check |

#### `/api/stats` Response Schema

```json
{
  "people_count": 3,
  "vehicle_count": 1,
  "fps": 28.4,
  "zone_in": 12,
  "zone_out": 9,
  "is_recording": false,
  "alerts_enabled": true,
  "tracking_enabled": true,
  "confidence": 0.4,
  "recent_alerts": [
    {
      "message": "People count (10) exceeded threshold (10)",
      "timestamp": "2024-01-15T14:32:01.123456"
    }
  ]
}
```

### Real-Time Webcam Integration

```bash
python main.py --source 0          # Default webcam
python main.py --source 1          # Secondary camera
python main.py --source rtsp://... # IP camera via RTSP
```

### Output Recording

```bash
python main.py --output outputs/recording.mp4  # Video: mp4v codec, 30 FPS
python main.py --log outputs/log.csv           # CSV: per-detection rows
```

---

## 7. Challenges & Optimizations

### 7.1 Object Tracking Without a Heavyweight Library

**Problem:** Ultralytics `track()` mode requires frame-stateful tracking which adds complexity for multi-threaded use. Using `model.predict()` per frame gives stateless detections.

**Solution:** A **custom centroid-based tracker** (`ObjectTracker` in `detector.py`) was implemented:
- Maintains a distance matrix between existing track centroids and new detection centroids.
- Assigns a track ID only if Euclidean distance < **100 px** and class IDs match (prevents ID-swapping across classes).
- Deregisters a track after **30 consecutive missing frames** (configurable via `track_buffer`).

```python
# Distance matrix computation (detector.py)
D = np.zeros((len(object_centroids), len(input_centroids)))
for i, oc in enumerate(object_centroids):
    for j, ic in enumerate(input_centroids):
        D[i, j] = np.sqrt((oc[0] - ic[0])**2 + (oc[1] - ic[1])**2)
```

### 7.2 Zone Counting Accuracy

**Problem:** Frame-level counting (checking position each frame) causes double-counting when an object hovers near the line.

**Solution:** The `ZoneCounter` uses a **crossed_ids set** — once a `track_id` crosses the line, it is added to this set and never counted again for that crossing event. Direction is determined by comparing current Y against previous Y:

```python
# Crossed top-to-bottom = IN; bottom-to-top = OUT
if prev_y < self.line_y <= current_y:
    self.zone.in_count += 1
```

### 7.3 Alert Spam Prevention

**Problem:** At 30 FPS, a single threshold breach would generate thousands of alerts per second.

**Solution:** The `AlertSystem` uses a **per-category cooldown timer**:

```python
# alerts.py
if current_time - self.last_people_alert >= self.cooldown_seconds:  # 5.0s default
    self._trigger_alert(alert)
    self.last_people_alert = current_time
```

### 7.4 Thread-Safe Web Streaming

**Problem:** The main detection loop writes frames at detection speed while the Flask generator reads at ~30 FPS for streaming. Without synchronization, partial writes cause torn frames.

**Solution:** Two independent `threading.Lock()` instances guard the frame buffer and stats dict separately, keeping lock contention minimal.

### 7.5 Speed Optimization

| Technique | Impact |
|---|---|
| `model(frame, verbose=False)` | Suppresses console I/O per frame (~1–2% overhead removed) |
| JPEG quality 80 (not 100) | Reduces stream payload ~3× with negligible perceptual loss |
| Daemon Flask thread | Flask does not block `KeyboardInterrupt` of the main loop |
| `time.sleep(0.033)` in generator | Caps streaming FPS at 30, prevents busy-wait on slow connections |

### 7.6 Model Compression (Future Path)

No model compression is currently applied. The following paths are available if needed:

- **ONNX export:** `yolo export model=yolov8s.pt format=onnx` — removes PyTorch runtime dependency; enables ONNX Runtime inference.
- **TensorRT FP16:** `format=engine half=True` — 2–4× latency reduction on NVIDIA hardware.
- **OpenVINO INT8:** `format=openvino` — for Intel CPU/iGPU deployment.

---

## 8. Installation & Usage

### Requirements

```
opencv-python>=4.8.0
ultralytics>=8.0.0
numpy>=1.24.0
flask>=3.0.0
```

GPU (optional):
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

### Install

```bash
git clone https://github.com/yourusername/yolo-detection-system.git
cd yolo-detection-system
pip install -r requirements.txt
```

### Run

```bash
# Webcam with web dashboard
python main.py --web

# Video file, save output
python main.py --source video.mp4 --output out.mp4 --log log.csv

# Headless (no display window), web only
python main.py --web --no-display

# Adjust confidence and thresholds
python main.py --confidence 0.5 --people-threshold 5 --vehicle-threshold 10
```

### Full CLI Reference

| Flag | Default | Description |
|---|---|---|
| `--source` / `-s` | `0` | Camera index or file path |
| `--web` / `-w` | `False` | Enable Flask web dashboard |
| `--web-port` | `5000` | Port for web server |
| `--model` / `-m` | `yolov8s.pt` | Model weights path |
| `--confidence` / `-c` | `0.4` | Detection confidence threshold |
| `--output` / `-o` | `None` | Output video path |
| `--log` / `-l` | `None` | CSV log output path |
| `--no-display` | `False` | Disable local OpenCV window |
| `--no-tracking` | `False` | Disable centroid tracker |
| `--no-zones` | `False` | Disable zone counting |
| `--no-alerts` | `False` | Disable alert system |
| `--people-threshold` | `10` | Alert trigger count for people |
| `--vehicle-threshold` | `15` | Alert trigger count for vehicles |

### Keyboard Controls (local window)

| Key | Action |
|---|---|
| `Q` | Quit |
| `S` | Save screenshot (`outputs/screenshots/`) |
| `R` | Toggle video recording |
| `+` / `-` | Increase / decrease confidence by 0.05 |
| `T` | Toggle centroid tracking |
| `Z` | Toggle zone count line |
| `A` | Toggle alert system |
| `H` | Show/hide keyboard help overlay |

---

## 9. Project Structure

```
yolo-detection-system/
├── main.py              # Entry point; CLI parsing; YOLOApplication orchestrator
├── detector.py          # YOLODetector (model loading, inference); ObjectTracker
├── counter.py           # ZoneCounter (line crossing); FrameCounter (per-frame totals)
├── alerts.py            # AlertSystem (cooldown-gated threshold alerts); AlertOverlay
├── recorder.py          # VideoRecorder (mp4v); CSVLogger; ScreenshotManager; SessionStats
├── web_server.py        # Flask routes; MJPEG generator; DashboardData; thread locks
├── config.py            # Config dataclass; KEYBOARD_CONTROLS dict; HELP_TEXT
├── YOLO.py              # Standalone prototype script (single-file reference implementation)
├── templates/
│   └── index.html       # Single-page dashboard (vanilla JS, CSS; no framework)
├── outputs/             # Auto-created; stores recordings, CSVs, screenshots
├── yolov8s.pt           # Pretrained COCO weights (~22 MB)
└── requirements.txt     # Python dependencies
```

---

*Generated from source analysis of the live codebase.*
