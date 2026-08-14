"""
Helmet / No-Helmet Detection — fully offline / local inference
----------------------------------------------------------------
Runs a real YOLOv8 model directly on your machine using the `ultralytics`
library. No hosted API, no per-frame network calls, no API key.

The model weights (best.pt, ~6 MB) are downloaded ONCE the first time you
run this script and then cached locally at:
    ~/.cache/huggingface/hub/
After that first download, everything runs fully offline.

If you want a 100% air-gapped setup (no internet at all, even for the first
run), manually download best.pt from:
    https://huggingface.co/sharathhhhh/safetyHelmet-detection-yolov8
and place it in this folder, then run with --model best.pt

Usage:
    python detect_local.py --source path/to/image.jpg
    python detect_local.py --source path/to/video.mp4
    python detect_local.py --source webcam
    python detect_local.py --source webcam --camera-index 1
    python detect_local.py --source rtsp://user:pass@192.168.1.50:554/stream1
    python detect_local.py --source image.jpg --model best.pt   # use local weights file
"""

import argparse
import sys
import threading
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
HF_REPO_ID = "sharathhhhh/safetyHelmet-detection-yolov8"
HF_FILENAME = "best.pt"
CONFIDENCE_THRESHOLD = 0.4
OUTPUT_DIR = Path("output")
VIOLATIONS_DIR = OUTPUT_DIR / "violations"


def is_violation_class(class_name: str) -> bool:
    name = class_name.lower()
    return "no" in name or "without" in name


def load_model(model_arg: str) -> YOLO:
    """Load either a local weights file or download+cache the HF model."""
    local_path = Path(model_arg) if model_arg else None
    if local_path and local_path.exists():
        print(f"Loading local weights: {local_path}")
        return YOLO(str(local_path))

    print(f"Fetching model weights from Hugging Face ({HF_REPO_ID})...")
    print("(This only happens once — cached locally after this.)")
    try:
        from huggingface_hub import hf_hub_download
        weights_path = hf_hub_download(repo_id=HF_REPO_ID, filename=HF_FILENAME)
    except Exception as e:
        sys.exit(
            f"Could not download model weights: {e}\n"
            f"If you have no internet access, manually download best.pt from\n"
            f"https://huggingface.co/{HF_REPO_ID} and run with --model best.pt"
        )
    return YOLO(weights_path)


class LiveStreamReader:
    """
    Reads frames from a webcam or RTSP stream in a background thread and
    always exposes the MOST RECENT frame.

    Why this matters for RTSP: cv2.VideoCapture buffers frames internally.
    If your model can't process frames as fast as the camera sends them,
    the buffer fills up and you end up watching increasingly stale/delayed
    footage. This class discards old buffered frames so you're always
    looking at "now", at the cost of not processing every single frame.

    Also auto-reconnects if the RTSP connection drops, which real cameras
    do periodically (network hiccups, camera reboots, etc.).
    """

    def __init__(self, source, is_rtsp=False, reconnect_delay=3):
        self.source = source
        self.is_rtsp = is_rtsp
        self.reconnect_delay = reconnect_delay
        self.cap = None
        self.latest_frame = None
        self.lock = threading.Lock()
        self.running = False
        self.connected = False

    def _open(self):
        cap = cv2.VideoCapture(self.source)
        if self.is_rtsp:
            # Keep OpenCV's internal buffer as small as possible so we don't
            # fall behind real-time (not all backends honor this, hence the
            # "always take the newest frame" logic below as the real fix).
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def start(self):
        self.cap = self._open()
        self.connected = self.cap.isOpened()
        if not self.connected and not self.is_rtsp:
            return False
        self.running = True
        self.thread = threading.Thread(target=self._reader_loop, daemon=True)
        self.thread.start()
        return True

    def _reader_loop(self):
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                self.connected = False
                if self.is_rtsp:
                    print(f"Stream not connected, retrying in {self.reconnect_delay}s...")
                    time.sleep(self.reconnect_delay)
                    self.cap = self._open()
                    continue
                else:
                    break

            ok, frame = self.cap.read()
            if not ok:
                self.connected = False
                if self.is_rtsp:
                    print(f"Lost RTSP stream, reconnecting in {self.reconnect_delay}s...")
                    self.cap.release()
                    time.sleep(self.reconnect_delay)
                    self.cap = self._open()
                    continue
                else:
                    break

            self.connected = True
            with self.lock:
                self.latest_frame = frame

    def read(self):
        """Returns (ok, frame) for the most recent frame available."""
        with self.lock:
            if self.latest_frame is None:
                return False, None
            return True, self.latest_frame.copy()

    def release(self):
        self.running = False
        if self.cap is not None:
            self.cap.release()


def draw_predictions(frame, result):
    """Draw bounding boxes on a frame from a single ultralytics Result."""
    violation_found = False
    names = result.names

    for box in result.boxes:
        conf = float(box.conf[0])
        if conf < CONFIDENCE_THRESHOLD:
            continue

        cls_id = int(box.cls[0])
        class_name = names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        violation = is_violation_class(class_name)
        color = (0, 0, 255) if violation else (0, 200, 0)  # BGR: red vs green
        if violation:
            violation_found = True

        label = f"{class_name} {conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(
            frame, label, (x1 + 2, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
        )

    return frame, violation_found


def run_on_image(model, image_path):
    OUTPUT_DIR.mkdir(exist_ok=True)
    VIOLATIONS_DIR.mkdir(parents=True, exist_ok=True)

    frame = cv2.imread(str(image_path))
    results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
    frame, violation_found = draw_predictions(frame, results[0])

    out_path = OUTPUT_DIR / f"annotated_{Path(image_path).name}"
    cv2.imwrite(str(out_path), frame)
    print(f"Saved annotated image to {out_path}")

    if violation_found:
        v_path = VIOLATIONS_DIR / f"violation_{Path(image_path).name}"
        cv2.imwrite(str(v_path), frame)
        print(f"⚠️  Helmet violation detected! Saved to {v_path}")
    else:
        print("✅ No violations detected.")


def run_on_video_stream(model, cap):
    """Handles plain files / a raw cv2.VideoCapture (used for video files)."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    VIOLATIONS_DIR.mkdir(parents=True, exist_ok=True)

    frame_count = 0
    print("Press 'q' to quit.")
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
        frame, violation_found = draw_predictions(frame, results[0])

        if violation_found and frame_count % 30 == 0:  # throttle saved snapshots
            v_path = VIOLATIONS_DIR / f"violation_{int(time.time())}.jpg"
            cv2.imwrite(str(v_path), frame)
            print(f"⚠️  Helmet violation detected! Saved to {v_path}")

        cv2.imshow("Helmet Detection - local model (press 'q' to quit)", frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def run_on_live_stream(model, reader: LiveStreamReader, window_title):
    """Handles webcam / RTSP via the threaded LiveStreamReader (always-latest-frame + auto-reconnect)."""
    OUTPUT_DIR.mkdir(exist_ok=True)
    VIOLATIONS_DIR.mkdir(parents=True, exist_ok=True)

    frame_count = 0
    print("Press 'q' to quit.")

    # Wait briefly for the first frame to arrive
    for _ in range(100):
        ok, frame = reader.read()
        if ok:
            break
        time.sleep(0.1)
    else:
        sys.exit("Timed out waiting for the first frame from the stream.")

    while True:
        ok, frame = reader.read()
        if not ok:
            time.sleep(0.05)
            continue

        results = model.predict(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
        frame, violation_found = draw_predictions(frame, results[0])

        if violation_found and frame_count % 30 == 0:  # throttle saved snapshots
            v_path = VIOLATIONS_DIR / f"violation_{int(time.time())}.jpg"
            cv2.imwrite(str(v_path), frame)
            print(f"⚠️  Helmet violation detected! Saved to {v_path}")

        cv2.imshow(window_title, frame)
        frame_count += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    reader.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description="Offline helmet / no-helmet detection")
    parser.add_argument(
        "--source", required=True,
        help="Path to an image or video file, or the word 'webcam'",
    )
    parser.add_argument(
        "--model", default=None,
        help="Path to a local .pt weights file (optional). If omitted, "
             f"downloads and caches the model from {HF_REPO_ID}.",
    )
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index (default 0)")
    parser.add_argument(
        "--reconnect-delay", type=int, default=3,
        help="Seconds to wait before retrying a dropped RTSP connection (default 3)",
    )
    args = parser.parse_args()

    model = load_model(args.model)

    source_lower = args.source.lower()

    if source_lower == "webcam":
        reader = LiveStreamReader(args.camera_index, is_rtsp=False)
        if not reader.start():
            sys.exit(f"Could not open webcam at index {args.camera_index}")
        run_on_live_stream(model, reader, "Helmet Detection - webcam (press 'q' to quit)")
        return

    if source_lower.startswith("rtsp://"):
        reader = LiveStreamReader(args.source, is_rtsp=True, reconnect_delay=args.reconnect_delay)
        print(f"Connecting to RTSP stream: {args.source}")
        reader.start()  # RTSP keeps retrying internally even if not connected yet
        run_on_live_stream(model, reader, "Helmet Detection - RTSP (press 'q' to quit)")
        return

    path = Path(args.source)
    if not path.exists():
        sys.exit(f"File not found: {path}")

    if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        run_on_image(model, path)
    elif path.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}:
        cap = cv2.VideoCapture(str(path))
        run_on_video_stream(model, cap)
    else:
        sys.exit(f"Unsupported file type: {path.suffix}")


if __name__ == "__main__":
    main()