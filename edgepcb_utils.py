"""EdgePCB-Inspect shared helpers.

Used in three places, so the logic is identical everywhere:
  * notebook 01 cuts full board images into training tiles,
  * notebooks 02/03 run board-level evaluation,
  * the Raspberry Pi inspector runs tiled inference on camera images.

PCB defects are tiny (often 10-40 px on a 3000 px board photo). Shrinking the whole
board to 640 px would erase them, so we cut the board into overlapping 640 px tiles,
detect on each tile, shift the boxes back to board coordinates and merge duplicates.
"""
from __future__ import annotations

import os
import pathlib
import sys
import time
from dataclasses import dataclass, field

import numpy as np

CLASS_NAMES = [
    "missing_hole",
    "mouse_bite",
    "open_circuit",
    "short",
    "spur",
    "spurious_copper",
]


# --------------------------------------------------------------------------- tiling
def tile_starts(length: int, tile: int, overlap: float) -> list[int]:
    """Start offsets along one axis so tiles cover [0, length) with the given overlap."""
    if length <= tile:
        return [0]
    stride = max(1, int(round(tile * (1.0 - overlap))))
    starts = list(range(0, length - tile + 1, stride))
    if starts[-1] != length - tile:
        starts.append(length - tile)  # last tile flush with the edge
    return starts


def make_tiles(height: int, width: int, tile: int = 640, overlap: float = 0.2) -> list[tuple[int, int, int, int]]:
    """Return tile rectangles (x1, y1, x2, y2) covering an image of the given size."""
    return [
        (x, y, min(x + tile, width), min(y + tile, height))
        for y in tile_starts(height, tile, overlap)
        for x in tile_starts(width, tile, overlap)
    ]


def boxes_in_tile(boxes: np.ndarray, tile_xyxy, min_visible: float = 0.5) -> np.ndarray:
    """Clip labelled boxes to one tile.

    boxes: (N, 5) array of [cls, x1, y1, x2, y2] in board pixels.
    Returns (M, 5) array in tile pixels, keeping boxes with at least `min_visible`
    of their area inside the tile (a defect cut in half is still worth learning).
    """
    if boxes is None or len(boxes) == 0:
        return np.zeros((0, 5), dtype=np.float32)
    tx1, ty1, tx2, ty2 = tile_xyxy
    b = np.asarray(boxes, dtype=np.float32)
    ix1 = np.clip(b[:, 1], tx1, tx2)
    iy1 = np.clip(b[:, 2], ty1, ty2)
    ix2 = np.clip(b[:, 3], tx1, tx2)
    iy2 = np.clip(b[:, 4], ty1, ty2)
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    area = np.clip(b[:, 3] - b[:, 1], 1e-6, None) * np.clip(b[:, 4] - b[:, 2], 1e-6, None)
    keep = (inter / area) >= min_visible
    out = np.stack([b[:, 0], ix1 - tx1, iy1 - ty1, ix2 - tx1, iy2 - ty1], axis=1)[keep]
    # drop slivers smaller than 2 px
    good = ((out[:, 3] - out[:, 1]) >= 2) & ((out[:, 4] - out[:, 2]) >= 2)
    return out[good]


def to_yolo_lines(boxes_px: np.ndarray, tile_w: int, tile_h: int) -> list[str]:
    """Convert [cls, x1, y1, x2, y2] tile-pixel boxes to YOLO label lines."""
    lines = []
    for c, x1, y1, x2, y2 in boxes_px:
        cx = (x1 + x2) / 2 / tile_w
        cy = (y1 + y2) / 2 / tile_h
        w = (x2 - x1) / tile_w
        h = (y2 - y1) / tile_h
        lines.append(f"{int(c)} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
    return lines


# --------------------------------------------------------------------------- merging
def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU matrix between (N,4) and (M,4) xyxy boxes."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.clip(area_a[:, None] + area_b[None, :] - inter, 1e-9, None)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float) -> list[int]:
    """Greedy non-maximum suppression; returns kept indices."""
    order = np.argsort(-scores)
    keep = []
    while len(order):
        i = order[0]
        keep.append(int(i))
        if len(order) == 1:
            break
        ious = box_iou(boxes[i : i + 1], boxes[order[1:]])[0]
        order = order[1:][ious < iou_thr]
    return keep


def merge_detections(dets: np.ndarray, iou_thr: float = 0.5) -> np.ndarray:
    """Class-wise NMS over detections gathered from overlapping tiles.

    dets: (N, 6) array [x1, y1, x2, y2, conf, cls] in board pixels.
    """
    if len(dets) == 0:
        return np.zeros((0, 6), dtype=np.float32)
    out = []
    for c in np.unique(dets[:, 5]):
        d = dets[dets[:, 5] == c]
        out.append(d[nms(d[:, :4], d[:, 4], iou_thr)])
    merged = np.concatenate(out, axis=0)
    return merged[np.argsort(-merged[:, 4])]


# --------------------------------------------------------------------------- detector
@dataclass
class BoardResult:
    detections: np.ndarray            # (N, 6) [x1, y1, x2, y2, conf, cls]
    names: list[str]
    n_tiles: int
    latency_ms: float                 # whole board, tiling + inference + merge
    tile_ms: list[float] = field(default_factory=list)

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for c in self.detections[:, 5].astype(int):
            out[self.names[c]] = out.get(self.names[c], 0) + 1
        return out


class DirectModel:
    """Runs an exported YOLOv8 model without PyTorch: .onnx, .tflite or an NCNN folder.

    All three take a 1x3x640x640 RGB image scaled to 0-1 and return 1x(4+classes)x8400:
    box centre x, centre y, width and height in pixels, then one score per class.
    """

    def __init__(self, path: str, imgsz: int = 640):
        if hasattr(os, "add_dll_directory"):  # Windows: use the runtime files installed in the venv
            for d in (pathlib.Path(sys.prefix), pathlib.Path(sys.prefix) / "Scripts"):
                if d.is_dir():
                    os.add_dll_directory(str(d))
        self.imgsz = imgsz
        self.names = list(CLASS_NAMES)
        p = pathlib.Path(path)
        if p.suffix == ".onnx":
            import onnxruntime as ort

            session = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
            name = session.get_inputs()[0].name
            self.run = lambda x: session.run(None, {name: x})[0][0]
        elif p.suffix == ".tflite":
            from ai_edge_litert.interpreter import Interpreter

            net = Interpreter(str(p), num_threads=max(1, (os.cpu_count() or 2) // 2))
            net.allocate_tensors()
            i, o = net.get_input_details()[0]["index"], net.get_output_details()[0]["index"]

            def run_tflite(x):
                net.set_tensor(i, x)
                net.invoke()
                return net.get_tensor(o)[0]

            self.run = run_tflite
        else:
            import ncnn

            net = ncnn.Net()
            net.load_param(str(p / "model.ncnn.param"))
            net.load_model(str(p / "model.ncnn.bin"))

            def run_ncnn(x):
                with net.create_extractor() as ex:
                    ex.input("in0", ncnn.Mat(x[0]).clone())
                    return np.array(ex.extract("out0")[1])

            self.run = run_ncnn

    def predict(self, crop_bgr: np.ndarray, conf: float, iou: float) -> np.ndarray:
        """Return (N, 6) [x1, y1, x2, y2, conf, cls] in crop pixels."""
        import cv2

        h, w = crop_bgr.shape[:2]
        size = self.imgsz
        scale = min(size / h, size / w)
        nh, nw = round(h * scale), round(w * scale)
        img = crop_bgr if (nh, nw) == (h, w) else cv2.resize(crop_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, left = round((size - nh) / 2 - 0.1), round((size - nw) / 2 - 0.1)
        canvas = np.full((size, size, 3), 114, dtype=np.uint8)
        canvas[top:top + nh, left:left + nw] = img
        x = np.ascontiguousarray(canvas[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0

        out = np.asarray(self.run(x)).T  # (8400, 4 + classes)
        cls = out[:, 4:].argmax(axis=1)
        score = out[np.arange(len(out)), 4 + cls]
        keep = score > conf
        if not keep.any():
            return np.zeros((0, 6), dtype=np.float32)
        box, cls, score = out[keep, :4].astype(np.float32), cls[keep], score[keep]
        if out[:, :4].max() <= 2.0:  # some exports give 0-1 coordinates
            box = box * size
        half = box[:, 2:] / 2
        xyxy = np.concatenate([box[:, :2] - half, box[:, :2] + half], axis=1)
        xyxy = (xyxy - [left, top, left, top]) / scale
        xyxy[:, [0, 2]] = xyxy[:, [0, 2]].clip(0, w)
        xyxy[:, [1, 3]] = xyxy[:, [1, 3]].clip(0, h)
        dets = np.concatenate([xyxy, score[:, None], cls[:, None]], axis=1).astype(np.float32)
        return merge_detections(dets, iou)


class UltralyticsModel:
    """Runs a .pt model with Ultralytics (needs PyTorch). Used in the training notebooks."""

    def __init__(self, path: str, imgsz: int = 640, device: str | None = None):
        from ultralytics import YOLO

        self.model, self.imgsz, self.device = YOLO(path, task="detect"), imgsz, device
        names = self.model.names
        self.names = [names[i] for i in sorted(names)] if isinstance(names, dict) else list(names)

    def predict(self, crop_bgr: np.ndarray, conf: float, iou: float) -> np.ndarray:
        kwargs = dict(imgsz=self.imgsz, conf=conf, iou=iou, verbose=False)
        if self.device is not None:
            kwargs["device"] = self.device
        r = self.model.predict(crop_bgr, **kwargs)[0]
        if r.boxes is None or not len(r.boxes):
            return np.zeros((0, 6), dtype=np.float32)
        return np.concatenate([r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()[:, None],
                               r.boxes.cls.cpu().numpy()[:, None]], axis=1)


class TiledDetector:
    """Runs a model tile by tile on a board image."""

    def __init__(self, model_path: str, tile: int = 640, overlap: float = 0.2,
                 conf: float = 0.25, iou: float = 0.5, imgsz: int = 640, device: str | None = None):
        if str(model_path).endswith(".pt"):
            self.model = UltralyticsModel(model_path, imgsz, device)
        else:
            self.model = DirectModel(model_path, imgsz)
        self.names = self.model.names
        self.tile, self.overlap = tile, overlap
        self.conf, self.iou = conf, iou

    def warmup(self, n: int = 2) -> None:
        dummy = np.zeros((self.tile, self.tile, 3), dtype=np.uint8)
        for _ in range(n):
            self.model.predict(dummy, self.conf, self.iou)

    def detect(self, image_bgr: np.ndarray) -> BoardResult:
        t0 = time.perf_counter()
        h, w = image_bgr.shape[:2]
        all_dets, tile_ms = [], []
        tiles = make_tiles(h, w, self.tile, self.overlap)
        for (x1, y1, x2, y2) in tiles:
            crop = image_bgr[y1:y2, x1:x2]
            ts = time.perf_counter()
            d = self.model.predict(crop, self.conf, self.iou)
            tile_ms.append((time.perf_counter() - ts) * 1000)
            if len(d):
                d[:, [0, 2]] += x1
                d[:, [1, 3]] += y1
                all_dets.append(d)
        dets = np.concatenate(all_dets, axis=0) if all_dets else np.zeros((0, 6), dtype=np.float32)
        dets = merge_detections(dets, self.iou)
        return BoardResult(dets, self.names, len(tiles), (time.perf_counter() - t0) * 1000, tile_ms)


# --------------------------------------------------------------------------- drawing
PALETTE = [(56, 56, 255), (151, 157, 255), (31, 112, 255), (29, 178, 255), (49, 210, 207), (10, 249, 72)]


def draw_detections(image_bgr: np.ndarray, result: BoardResult, verdict: str | None = None) -> np.ndarray:
    """Return a copy of the image with boxes, labels and an optional PASS/FAIL banner."""
    import cv2

    out = image_bgr.copy()
    scale = max(1.0, max(out.shape[:2]) / 1600)
    thick = max(2, int(2 * scale))
    for x1, y1, x2, y2, conf, cls in result.detections:
        color = PALETTE[int(cls) % len(PALETTE)]
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        cv2.rectangle(out, p1, p2, color, thick)
        label = f"{result.names[int(cls)]} {conf:.2f}"
        cv2.putText(out, label, (p1[0], max(0, p1[1] - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6 * scale, color, thick, cv2.LINE_AA)
    if verdict:
        color = (60, 180, 75) if verdict == "PASS" else (40, 40, 220)
        cv2.rectangle(out, (0, 0), (int(260 * scale), int(70 * scale)), color, -1)
        cv2.putText(out, verdict, (int(15 * scale), int(52 * scale)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.6 * scale, (255, 255, 255), max(2, int(3 * scale)), cv2.LINE_AA)
    return out


# --------------------------------------------------------------------------- evaluation
def match_board(dets: np.ndarray, gt: np.ndarray, iou_thr: float = 0.3) -> tuple[int, int, int]:
    """Greedy class-aware matching on one board.

    dets: (N, 6) [x1, y1, x2, y2, conf, cls];  gt: (M, 5) [cls, x1, y1, x2, y2].
    Returns (true_positives, false_positives, false_negatives).
    A lower IoU (0.3) is used because tiny defects have loose, hand-drawn boxes.
    """
    if len(gt) == 0:
        return 0, len(dets), 0
    if len(dets) == 0:
        return 0, 0, len(gt)
    matched_gt = set()
    tp = 0
    ious = box_iou(dets[:, :4], gt[:, 1:5])
    for i in np.argsort(-dets[:, 4]):
        best, best_j = 0.0, -1
        for j in range(len(gt)):
            if j in matched_gt or int(gt[j, 0]) != int(dets[i, 5]):
                continue
            if ious[i, j] > best:
                best, best_j = ious[i, j], j
        if best >= iou_thr:
            matched_gt.add(best_j)
            tp += 1
    return tp, len(dets) - tp, len(gt) - tp
