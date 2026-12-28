"""EdgePCB-Inspect dashboard.

  streamlit run dashboard.py            # then open http://<pi-ip>:8501 from any laptop on the network

Reads the SQLite log written by inspector.py. The 'Try an image' tab runs the model
on an uploaded photo, so the dashboard also works as a demo without the camera.
"""
from __future__ import annotations

import os
import pathlib
import sqlite3

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import yaml

HERE = pathlib.Path(__file__).resolve().parent
CFG = yaml.safe_load(pathlib.Path(os.environ.get("EDGEPCB_CONFIG", HERE / "config.yaml")).read_text(encoding="utf-8"))
DB_PATH = HERE / CFG["storage"]["db"]

st.set_page_config(page_title="EdgePCB-Inspect", page_icon="🔍", layout="wide")
st.title("EdgePCB-Inspect")
st.caption("PCB defect inspection on the edge · live results from the inspection log")


@st.cache_data(ttl=5)
def load():
    if not DB_PATH.exists():
        return pd.DataFrame(), pd.DataFrame()
    con = sqlite3.connect(DB_PATH)
    insp = pd.read_sql_query(
        "SELECT i.inspection_id, i.timestamp, i.verdict, i.inference_ms, i.n_tiles, i.image_path,"
        " m.precision, m.path AS model, d.name AS device"
        " FROM inspection i LEFT JOIN model_version m USING(model_id) LEFT JOIN device d USING(device_id)"
        " ORDER BY i.inspection_id DESC", con)
    defects = pd.read_sql_query("SELECT * FROM defect", con)
    con.close()
    if len(insp):
        insp["timestamp"] = pd.to_datetime(insp["timestamp"])
    return insp, defects


@st.cache_resource
def detector():
    from edgepcb_utils import TiledDetector
    d = CFG["detection"]
    return TiledDetector(str(HERE / CFG["model"]), tile=d["tile"], overlap=d["overlap"], conf=d["conf"], iou=d["iou"])


tab_live, tab_try = st.tabs(["Inspection log", "Try an image"])

with tab_live:
    insp, defects = load()
    if insp.empty:
        st.info("No inspections yet. Run `python inspector.py` to inspect a board.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        n = len(insp)
        fails = int((insp.verdict == "FAIL").sum())
        c1.metric("Boards inspected", n)
        c2.metric("Failed", fails, f"{fails / n:.0%} of boards", delta_color="off")
        c3.metric("Defects found", len(defects))
        c4.metric("Median time per board", f"{insp.inference_ms.median() / 1000:.1f} s")

        left, right = st.columns([3, 2])
        with left:
            st.subheader("Defects by type")
            if len(defects):
                st.bar_chart(defects["class"].value_counts().rename("count"))
            else:
                st.write("No defects logged yet.")
        with right:
            st.subheader("Verdicts")
            st.bar_chart(insp["verdict"].value_counts().rename("boards"))

        st.subheader("Recent inspections")
        st.dataframe(insp[["inspection_id", "timestamp", "verdict", "inference_ms", "n_tiles", "precision", "device"]]
                     .head(50), hide_index=True, use_container_width=True)

        st.subheader("Inspect one result")
        pick = st.selectbox("Inspection", insp["inspection_id"].tolist(),
                            format_func=lambda i: f"#{i} · {insp.set_index('inspection_id').loc[i, 'verdict']}")
        row = insp.set_index("inspection_id").loc[pick]
        img_path = HERE / row["image_path"]
        cols = st.columns([3, 2])
        if img_path.exists():
            cols[0].image(str(img_path), use_container_width=True)
        cols[1].dataframe(defects[defects.inspection_id == pick][["class", "confidence", "x1", "y1", "x2", "y2"]]
                          .round(2), hide_index=True)
    st.button("Refresh")

with tab_try:
    up = st.file_uploader("Upload a PCB photo", type=["jpg", "jpeg", "png"])
    if up is not None:
        from edgepcb_utils import draw_detections
        img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        with st.spinner("Running tiled detection ..."):
            res = detector().detect(img)
        verdict = "FAIL" if len(res.detections) and res.detections[:, 4].max() >= CFG["detection"]["fail_conf"] else "PASS"
        st.subheader(f"{verdict} · {len(res.detections)} defects · {res.latency_ms / 1000:.1f} s · {res.n_tiles} tiles")
        st.image(cv2.cvtColor(draw_detections(img, res, verdict), cv2.COLOR_BGR2RGB), use_container_width=True)
        if res.counts():
            st.write(res.counts())
