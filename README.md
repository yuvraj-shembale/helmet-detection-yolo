# Helmet Detection — Fully Offline / No API Calls

This is a drop-in alternative to the Roboflow-API version: same idea (green
box = helmet, red box = no helmet, violations saved to `output/violations/`),
but it runs a real YOLOv8 model **directly on your machine** using the
`ultralytics` library — no hosted API, no per-frame network calls, no API
key, no rate limits.

Model used: [`sharathhhhh/safetyHelmet-detection-yolov8`](https://huggingface.co/sharathhhhh/safetyHelmet-detection-yolov8)
(Apache 2.0 licensed, classes `with_helmet` / `without_helmet`).

## 1. Setup in VS Code

Same as before:

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# macOS/Linux: source venv/bin/activate

pip install -r requirements.txt
```

Then select the `venv` interpreter in VS Code (`Ctrl+Shift+P` →
**Python: Select Interpreter**).

No `.env` file, no API key needed for this version.

## 2. First run downloads the model once

The first time you run the script, it fetches `best.pt` (~6 MB) from
Hugging Face and caches it at `~/.cache/huggingface/hub/`. Every run after
that loads straight from the local cache — **zero network calls during
detection**, even for live webcam/video.

## 3. Run it

```bash
# Image
python detect_local.py --source path/to/photo.jpg

# Video file
python detect_local.py --source path/to/video.mp4

# Webcam (live)
python detect_local.py --source webcam

# RTSP camera (live)
python detect_local.py --source "rtsp://username:password@192.168.1.50:554/stream1"
```

Press `q` to close the video/webcam/RTSP window.

### RTSP notes

- Wrap the URL in quotes if it contains special characters (very common with
  passwords).
- Your camera's exact RTSP URL format depends on the manufacturer — check
  the camera's manual or admin page. Common patterns:
  - Hikvision: `rtsp://user:pass@IP:554/Streaming/Channels/101`
  - Dahua: `rtsp://user:pass@IP:554/cam/realmonitor?channel=1&subtype=0`
  - Generic ONVIF: `rtsp://user:pass@IP:554/stream1`
- The script automatically:
  - Always processes the **most recent** frame rather than a buffered/stale
    one, so detections stay in sync with real time even if your machine
    can't keep up frame-for-frame with the camera's frame rate.
  - **Auto-reconnects** if the stream drops (network hiccup, camera reboot,
    etc.), retrying every 3 seconds by default — adjust with
    `--reconnect-delay 5`.
- To test your RTSP URL is valid before wiring it into this script, you can
  play it in VLC: `Media → Open Network Stream` → paste the URL.

## 4. Fully air-gapped option (no internet at all)

If you need this to work on a machine with zero internet access:

1. On any machine with internet, download `best.pt` from
   https://huggingface.co/sharathhhhh/safetyHelmet-detection-yolov8/blob/main/best.pt
2. Copy it into this project folder.
3. Run with the local path explicitly:
   ```bash
   python detect_local.py --source photo.jpg --model best.pt
   ```

From that point on, nothing this script does touches the network.

## Notes

- Runs on CPU by default — fine for images and non-demanding video. For
  smooth real-time webcam detection on a laptop without a GPU, expect maybe
  5–15 FPS depending on your CPU; on a CUDA GPU it'll be much faster
  automatically (ultralytics auto-detects CUDA if available).
- Because inference is local, there's no `--sample-every` flag like the API
  version — every frame gets processed since there's no rate limit or cost
  to worry about.
- Want higher accuracy or a different domain (e.g. construction hard hats
  instead of two-wheeler riders)? You can fine-tune this same architecture
  yourself with `ultralytics`'s `model.train()` on any of the Roboflow
  helmet datasets from before — that training run is local/offline too,
  it just takes a GPU and some time instead of an API call.

## Troubleshooting

- **Slow / laggy webcam** → CPU-only inference on the `n`/nano-class model
  is usually fine, but if it's choppy, lower your webcam resolution or add
  `--camera-index` frame-skipping logic (ask if you'd like this added).
- **"Could not download model weights"** → you have no internet on first
  run; follow the air-gapped steps above.
- **Wrong bounding boxes / poor accuracy** → this is a small, unofficial
  community-trained model — good for prototyping, but for production
  accuracy you'll likely want to fine-tune on a larger/more relevant
  dataset (see `README.md` from the API version for dataset sources).