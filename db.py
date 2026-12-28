"""SQLite inspection log. Tables follow the ERD in the project proposal:
DEVICE 1-N INSPECTION, MODEL_VERSION 1-N INSPECTION, INSPECTION 1-N DEFECT, INSPECTION 1-0..1 ALERT.
"""
from __future__ import annotations

import pathlib
import sqlite3
from datetime import datetime, timezone

SCHEMA = """
CREATE TABLE IF NOT EXISTS device (
    device_id   INTEGER PRIMARY KEY,
    name        TEXT UNIQUE NOT NULL,
    type        TEXT,
    location    TEXT
);
CREATE TABLE IF NOT EXISTS model_version (
    model_id     INTEGER PRIMARY KEY,
    path         TEXT UNIQUE NOT NULL,
    architecture TEXT,
    precision    TEXT
);
CREATE TABLE IF NOT EXISTS inspection (
    inspection_id INTEGER PRIMARY KEY,
    device_id     INTEGER REFERENCES device(device_id),
    model_id      INTEGER REFERENCES model_version(model_id),
    timestamp     TEXT NOT NULL,
    image_path    TEXT,
    verdict       TEXT CHECK (verdict IN ('PASS', 'FAIL')),
    inference_ms  REAL,
    n_tiles       INTEGER
);
CREATE TABLE IF NOT EXISTS defect (
    defect_id     INTEGER PRIMARY KEY,
    inspection_id INTEGER REFERENCES inspection(inspection_id) ON DELETE CASCADE,
    class         TEXT,
    confidence    REAL,
    x1 REAL, y1 REAL, x2 REAL, y2 REAL
);
CREATE TABLE IF NOT EXISTS alert (
    alert_id      INTEGER PRIMARY KEY,
    inspection_id INTEGER UNIQUE REFERENCES inspection(inspection_id) ON DELETE CASCADE,
    signal        TEXT,
    sent_at       TEXT,
    acknowledged  INTEGER DEFAULT 0
);
"""


def precision_from_path(path: str) -> str:
    p = path.lower()
    if "int8" in p:
        return "INT8"
    if "ncnn" in p or "fp16" in p or "half" in p:
        return "FP16"
    return "FP32"


class InspectionDB:
    def __init__(self, path: str):
        pathlib.Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.execute("PRAGMA foreign_keys = ON")
        self.con.executescript(SCHEMA)
        self.con.commit()

    def _get_or_create(self, table: str, key_col: str, key: str, values: dict) -> int:
        id_col = {"device": "device_id", "model_version": "model_id"}[table]
        row = self.con.execute(f"SELECT {id_col} FROM {table} WHERE {key_col} = ?", (key,)).fetchone()
        if row:
            return row[0]
        cols = [key_col, *values]
        cur = self.con.execute(
            f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
            (key, *values.values()),
        )
        self.con.commit()
        return cur.lastrowid

    def device_id(self, name: str, type_: str, location: str) -> int:
        return self._get_or_create("device", "name", name, {"type": type_, "location": location})

    def model_id(self, path: str, architecture: str = "YOLOv8n") -> int:
        return self._get_or_create("model_version", "path", path,
                                   {"architecture": architecture, "precision": precision_from_path(path)})

    def log_inspection(self, device_id: int, model_id: int, image_path: str, verdict: str,
                       result, signal: str | None = None) -> int:
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        cur = self.con.execute(
            "INSERT INTO inspection (device_id, model_id, timestamp, image_path, verdict, inference_ms, n_tiles)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            (device_id, model_id, now, image_path, verdict, float(result.latency_ms), int(result.n_tiles)),
        )
        iid = cur.lastrowid
        self.con.executemany(
            "INSERT INTO defect (inspection_id, class, confidence, x1, y1, x2, y2) VALUES (?, ?, ?, ?, ?, ?, ?)",
            [(iid, result.names[int(c)], float(conf), float(x1), float(y1), float(x2), float(y2))
             for x1, y1, x2, y2, conf, c in result.detections],
        )
        if signal:
            self.con.execute("INSERT INTO alert (inspection_id, signal, sent_at) VALUES (?, ?, ?)",
                             (iid, signal, now))
        self.con.commit()
        return iid

    def mark_acknowledged(self, inspection_id: int) -> None:
        self.con.execute("UPDATE alert SET acknowledged = 1 WHERE inspection_id = ?", (inspection_id,))
        self.con.commit()
