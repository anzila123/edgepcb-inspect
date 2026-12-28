"""EdgePCB-Inspect — live PCB inspection on a Raspberry Pi.

Examples
  python inspector.py                                   # camera, press SPACE to inspect, Q to quit
  python inspector.py --headless                        # camera, press Enter in the terminal
  python inspector.py --source models/test_boards       # inspect every image in a folder
  python inspector.py --source board.jpg --no-serial    # one image, no ESP32 attached

Each inspection: tile the image, run the model on every tile, merge boxes, decide
PASS/FAIL, save an annotated image, log everything to SQLite and signal the ESP32-S3.
"""
from __future__ import annotations

import argparse
import pathlib
import sys
import time
from datetime import datetime

import cv2
import yaml

from db import InspectionDB
from edgepcb_utils import TiledDetector, draw_detections

HERE = pathlib.Path(__file__).resolve().parent
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------------------------------------------------------- camera
class Camera:
    """Pi Camera via Picamera2 when available, otherwise an OpenCV (USB) camera."""

    def __init__(self, cfg: dict):
        self.picam = None
        self.cap = None
        kind = cfg.get("type", "auto")
        if kind in ("auto", "picamera2"):
            try:
                from picamera2 import Picamera2

                self.picam = Picamera2()
                still = self.picam.create_still_configuration(
                    main={"size": (cfg["width"], cfg["height"]), "format": "RGB888"},
                    lores={"size": (1280, 720)}, display="lores")
                self.picam.configure(still)
                self.picam.start()
                time.sleep(1.0)  # let exposure settle
                print("Camera: Pi Camera (Picamera2)")
                return
            except Exception as e:  # not a Pi, or no camera attached
                if kind == "picamera2":
                    raise
                print(f"Picamera2 not available ({e}); trying OpenCV camera")
        self.cap = cv2.VideoCapture(cfg.get("index", 0))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, cfg["width"])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cfg["height"])
        if not self.cap.isOpened():
            raise RuntimeError("No camera found. Use --source <image or folder> to test without one.")
        print("Camera: OpenCV device", cfg.get("index", 0))

    def preview(self):
        if self.picam is not None:
            frame = self.picam.capture_array("lores")
            return cv2.cvtColor(frame, cv2.COLOR_YUV420p2BGR) if frame.ndim == 2 else frame
        ok, frame = self.cap.read()
        return frame if ok else None

    def capture(self):
        if self.picam is not None:
            return self.picam.capture_array("main")  # RGB888 in Picamera2 is BGR byte order
        for _ in range(3):  # flush stale frames
            self.cap.read()
        ok, frame = self.cap.read()
        return frame if ok else None

    def close(self):
        if self.picam is not None:
            self.picam.stop()
        if self.cap is not None:
            self.cap.release()


# --------------------------------------------------------------------------- ESP32 link
class AlertLink:
    """Sends PASS/FAIL to the ESP32-S3 over USB serial. Does nothing if disabled or absent."""

    def __init__(self, cfg: dict, enabled: bool):
        self.ser = None
        if not (enabled and cfg.get("enabled", True)):
            return
        try:
            import serial
            from serial.tools import list_ports
        except ImportError:
            print("pyserial not installed; ESP32 alerts disabled")
            return
        port = cfg.get("port", "auto")
        if port == "auto":
            candidates = [p.device for p in list_ports.comports()
                          if any(k in (p.description or "") + (p.device or "")
                                 for k in ("ACM", "USB", "ESP", "CP210", "CH340"))]
            port = candidates[0] if candidates else None
        if not port:
            print("ESP32 not found; alerts disabled (inspection still works)")
            return
        try:
            self.ser = serial.Serial(port, cfg.get("baud", 115200), timeout=0.5)
            time.sleep(2.0)  # board resets when the port opens
            self.ser.reset_input_buffer()
            print("ESP32 connected on", port)
        except Exception as e:
            print(f"Could not open {port}: {e}; alerts disabled")

    def send(self, verdict: str) -> bool:
        """Returns True if the ESP32 acknowledged the message."""
        if self.ser is None:
            return False
        self.ser.write(f"{verdict}\n".encode())
        reply = self.ser.readline().decode(errors="ignore").strip()
        return reply == f"ACK {verdict}"

    @property
    def connected(self) -> bool:
        return self.ser is not None


# --------------------------------------------------------------------------- inspection
class Inspector:
    def __init__(self, cfg: dict, use_serial: bool):
        self.cfg = cfg
        d = cfg["detection"]
        model_path = str((HERE / cfg["model"]).resolve())
        print("Loading model", model_path)
        self.detector = TiledDetector(model_path, tile=d["tile"], overlap=d["overlap"],
                                      conf=d["conf"], iou=d["iou"])
        self.detector.warmup()
        self.fail_conf = d["fail_conf"]
        self.db = InspectionDB(str(HERE / cfg["storage"]["db"]))
        dev = cfg["device"]
        self.device_id = self.db.device_id(dev["name"], dev["type"], dev["location"])
        self.model_id = self.db.model_id(cfg["model"], cfg.get("architecture", "YOLOv8n"))
        self.images_dir = HERE / cfg["storage"]["images"]
        self.images_dir.mkdir(parents=True, exist_ok=True)
        self.alert = AlertLink(cfg.get("serial", {}), use_serial)

    def inspect(self, image_bgr, label: str = "camera"):
        result = self.detector.detect(image_bgr)
        failing = result.detections[result.detections[:, 4] >= self.fail_conf] if len(result.detections) else []
        verdict = "FAIL" if len(failing) else "PASS"
        annotated = draw_detections(image_bgr, result, verdict)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        out_path = self.images_dir / f"{stamp}_{verdict}_{pathlib.Path(label).stem}.jpg"
        cv2.imwrite(str(out_path), annotated, [cv2.IMWRITE_JPEG_QUALITY, 90])
        signal = None
        if self.alert.connected:
            signal = "red LED + buzzer" if verdict == "FAIL" else "green LED"
        iid = self.db.log_inspection(self.device_id, self.model_id,
                                     str(out_path.relative_to(HERE)), verdict, result, signal)
        if self.alert.connected and self.alert.send(verdict):
            self.db.mark_acknowledged(iid)
        counts = ", ".join(f"{k}×{v}" for k, v in result.counts().items()) or "no defects"
        print(f"[{verdict}] {label}: {counts} | {result.latency_ms:.0f} ms, "
              f"{result.n_tiles} tiles | saved {out_path.name}")
        return verdict, annotated, result


def fit_to_screen(img, max_w=1280, max_h=720):
    h, w = img.shape[:2]
    s = min(max_w / w, max_h / h, 1.0)
    return cv2.resize(img, (int(w * s), int(h * s))) if s < 1 else img


def run_files(insp: Inspector, source: pathlib.Path, show: bool):
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in IMAGE_EXT) if source.is_dir() else [source]
    if not files:
        sys.exit(f"No images found in {source}")
    stats = {"PASS": 0, "FAIL": 0}
    for f in files:
        img = cv2.imread(str(f))
        if img is None:
            print("Skipping unreadable", f)
            continue
        verdict, annotated, _ = insp.inspect(img, f.name)
        stats[verdict] += 1
        if show:
            cv2.imshow("EdgePCB-Inspect", fit_to_screen(annotated))
            if cv2.waitKey(0 if len(files) == 1 else 800) & 0xFF == ord("q"):
                break
    print(f"Done: {stats['PASS']} PASS, {stats['FAIL']} FAIL")


def run_camera(insp: Inspector, cam_cfg: dict, headless: bool):
    cam = Camera(cam_cfg)
    try:
        if headless:
            while True:
                if input("Place a board and press Enter (q + Enter to quit): ").strip().lower() == "q":
                    break
                frame = cam.capture()
                if frame is not None:
                    insp.inspect(frame)
        else:
            last = None
            print("SPACE = inspect board, Q = quit")
            while True:
                frame = cam.preview()
                if frame is not None:
                    view = frame.copy()
                    cv2.putText(view, "SPACE: inspect   Q: quit", (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                                1.0, (255, 255, 255), 2, cv2.LINE_AA)
                    cv2.imshow("EdgePCB-Inspect live", fit_to_screen(view))
                key = cv2.waitKey(30) & 0xFF
                if key == ord("q"):
                    break
                if key == ord(" "):
                    still = cam.capture()
                    if still is not None:
                        _, last, _ = insp.inspect(still)
                        cv2.imshow("EdgePCB-Inspect result", fit_to_screen(last))
    finally:
        cam.close()
        cv2.destroyAllWindows()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(HERE / "config.yaml"))
    ap.add_argument("--source", help="image file or folder; omit to use the camera")
    ap.add_argument("--model", help="override the model path in config.yaml")
    ap.add_argument("--headless", action="store_true", help="no windows (SSH / no monitor)")
    ap.add_argument("--no-serial", action="store_true", help="do not talk to the ESP32")
    args = ap.parse_args()

    cfg = yaml.safe_load(pathlib.Path(args.config).read_text(encoding="utf-8"))
    if args.model:
        cfg["model"] = args.model
    insp = Inspector(cfg, use_serial=not args.no_serial)
    if args.source:
        run_files(insp, pathlib.Path(args.source), show=not args.headless)
    else:
        run_camera(insp, cfg["camera"], args.headless)


if __name__ == "__main__":
    main()
