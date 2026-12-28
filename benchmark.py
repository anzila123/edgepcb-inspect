"""Benchmark every exported model on this device (laptop or Raspberry Pi).

  python benchmark.py                          # all models in models/, boards in models/test_boards
  python benchmark.py --boards 10 --models models/best_int8.tflite models/best.onnx

For each model it reports per-tile and per-board latency, and, because the test boards
come with their labels, board-level defect recall/precision. Results are written to
results/<name>_benchmark.csv and .md.
"""
from __future__ import annotations

import argparse
import csv
import pathlib
import platform
import statistics

import cv2
import numpy as np

from edgepcb_utils import TiledDetector, match_board

HERE = pathlib.Path(__file__).resolve().parent


def find_models(folder: pathlib.Path) -> list[pathlib.Path]:
    found = [p for p in folder.iterdir()
             if p.suffix in {".pt", ".onnx", ".tflite"} or (p.is_dir() and p.name.endswith("_ncnn_model"))]
    found += list(folder.glob("*_saved_model/*int8.tflite"))
    return sorted(set(found))


def label_for(p: pathlib.Path) -> str:
    n = p.name.lower()
    if n.endswith(".pt"):
        return "PyTorch FP32"
    if n.endswith(".onnx"):
        return "ONNX INT8" if "int8" in n else "ONNX FP32"
    if n.endswith(".tflite"):
        return "TFLite INT8" if "int8" in n else "TFLite FP32"
    if "ncnn" in n:
        return "NCNN FP16"
    return p.name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="model files/folders (default: everything in models/)")
    ap.add_argument("--board-dir", default=str(HERE / "models" / "test_boards"))
    ap.add_argument("--boards", type=int, default=10, help="how many test boards to time")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--name", default="pi", help="prefix of the result files, e.g. pi or laptop")
    args = ap.parse_args()

    models = [pathlib.Path(m) for m in args.models] if args.models else find_models(HERE / "models")
    boards = sorted(pathlib.Path(args.board_dir).glob("*.jpg"))
    if len(boards) > args.boards:  # spread the picks so every defect type is covered
        boards = [boards[i] for i in np.linspace(0, len(boards) - 1, args.boards).astype(int)]
    if not models or not boards:
        raise SystemExit("Need models in models/ and test boards in models/test_boards (from pi_models.zip)")
    print(f"{platform.machine()} · {len(models)} models · {len(boards)} boards\n")

    rows = []
    for mp in models:
        print("==>", label_for(mp), mp.name)
        try:
            det = TiledDetector(str(mp), conf=args.conf)
            det.warmup(3)
        except Exception as e:  # one unsupported format must not stop the others
            print("    skipped:", str(e).splitlines()[0][:150] if str(e) else type(e).__name__)
            continue
        TP = FP = FN = 0
        board_ms, tile_ms = [], []
        for b in boards:
            img = cv2.imread(str(b))
            res = det.detect(img)
            board_ms.append(res.latency_ms)
            tile_ms += res.tile_ms
            gt_file = b.with_suffix(".txt")
            if gt_file.exists():
                tp, fp, fn = match_board(res.detections, np.loadtxt(gt_file, ndmin=2))
                TP += tp; FP += fp; FN += fn
        size = (sum(f.stat().st_size for f in mp.rglob("*") if f.is_file()) if mp.is_dir() else mp.stat().st_size) / 1e6
        row = {
            "model": label_for(mp),
            "file": mp.name,
            "size_MB": round(size, 1),
            "ms_per_tile": round(statistics.median(tile_ms), 1),
            "ms_per_board": round(statistics.median(board_ms), 0),
            "tiles_per_board": res.n_tiles,
            "defect_recall": round(TP / max(TP + FN, 1), 3),
            "precision": round(TP / max(TP + FP, 1), 3),
        }
        rows.append(row)
        print("   ", row)

    if not rows:
        raise SystemExit("No model could be loaded")
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with open(out / f"{args.name}_benchmark.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    header = "| Model | Size (MB) | ms / tile | ms / board | Defect recall | Precision |\n|---|---|---|---|---|---|\n"
    lines = [f"| {r['model']} | {r['size_MB']} | {r['ms_per_tile']} | {r['ms_per_board']:.0f} | "
             f"{r['defect_recall']} | {r['precision']} |" for r in rows]
    (out / f"{args.name}_benchmark.md").write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + header + "\n".join(lines))
    print("\nSaved in", out)


if __name__ == "__main__":
    main()
