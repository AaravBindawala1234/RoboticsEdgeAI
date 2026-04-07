# Drone Feed Analysis System — Multi-Threaded Edition

Real-time drone analysis using **YOLO-World** for open-vocabulary detection and
**Qwen2-VL-2B-Instruct** running locally on your RTX Laptop — **no API keys, no internet required at runtime**.

## Features

1. **Decoupled Architecture**: 
   The main UI simply renders frames and scrolls smoothly at 30+ fps. A dedicated background `YOLOWorker` takes care of pinging the GPU for YOLO bounding boxes asynchronously. The 2-Billion parameter Vision Language Model further executes in its own queue on an isolated thread. Zero freezing.
2. **AnalysisRegistry Deduplication**:
   Objects are mathematically tracked using `TemporalTracker`. If an object is registered and analyzed by the VLM once, it will not be submitted again *unless* its bounding box grows by 50%+ (meaning the drone flew significantly closer for a much clearer view).
3. **Research Mode DVR**:
   Load in `.mp4` payloads instead of an active camera. Use `[`/`]` to change speed, `a`/`d` to scan forward/backward 5 seconds.
4. **Recording Mode**:
   Execute with `--record output.mp4` and the system will intelligently export the exact visual feed, tactical overlays, and telemetry out to an MP4 video (automatically exiting seamlessly when finished).

## Hardware Profile & Memory Efficiency

The setup runs cleanly in PyTorch's `low_cpu_mem_usage` environment.

| Component | VRAM |
|-----------|------|
| Qwen2-VL-2B activations | ~1.5 GB |
| YOLOv8x-worldv2         | ~2.4 GB |
| CUDA/driver overhead    | ~0.3 GB |
| **Total peak**          | **~4.2 GB** ✓ (extremely lightweight) |

---

## Quick Start

### 1. Run the setup script (Ubuntu)

```bash
chmod +x setup_ubuntu.sh
./setup_ubuntu.sh
```

### 2. Activate the virtualenv

```bash
source venv/bin/activate
```

### 3. Edit `config.py`

```python
config.video_source = 2        # your /dev/videoN index or local filepath.
config.use_case = "industrial" # industrial / military / search_rescue / wildlife / general
```

### 4. Run Live Detection

```bash
python main.py
python main.py --use-case military
python main.py --vram-check        # check VRAM before loading models
python main.py --no-vlm            # detection only, fast startup
```

### 5. Run Offline / Research Recording

```bash
python main.py --source /path/to/drone/foo.mp4 --record foo_annotated.mp4
```

---

## Controls

| Key | Action |
|-----|--------|
| `Q` / `ESC` | Quit |
| `SPACE` | Pause / Resume |
| `C` | Clear results + reset deduplication tracker |
| `S` | Save current frame snapshot |
| `V` | Log current VRAM usage to terminal |
| `+` / `-` | Adjust YOLO confidence threshold |
| `1`–`5` | Switch use case live |
| `[` / `]` | [Research Mode] Change Playback Speed |
| `A` / `D` | [Research Mode] Seek Forward/Backward |

---

## Files

```
drone_analysis/
├── main.py            Multi-threaded orchestrator
├── config.py          All settings
├── capture.py         V4L2 video capture + Research DVR controls
├── detector.py        YOLOv8x-World + AnalysisRegistry deduplicator
├── local_vlm.py       Qwen2-VL-2B-Instruct Engine
├── analyzer.py        VLM analysis queue listener
├── display.py         OpenCV tactical UI interface
├── profiler.py        Logs and profiles backend telemetry
├── find_camera.py     Camera listing
└── vram_monitor.py    Script to track Linux GPU health
```
