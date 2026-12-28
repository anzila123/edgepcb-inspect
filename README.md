# EdgePCB-Inspect

PCB defect detection built for low-cost edge hardware. A YOLOv8n model, fine-tuned on public PCB defect data and quantized to INT8, finds six defect types (missing hole, mouse bite, open circuit, short, spur, spurious copper), gives a PASS/FAIL verdict per board and logs every inspection.

![Test board marked FAIL with five missing holes](docs/example_board.jpg)

Close-ups of a missing hole, mouse bite, open circuit and spurious copper found on a board design the model never saw in training:

![Four detected defects](docs/close_ups.jpg)

**Status:** the model is trained and tested, and the app runs on an ordinary CPU, with no GPU. The Raspberry Pi and ESP32-S3 code is included but has not been run on that hardware yet.

**Results on two board designs never seen in training:** mAP@50 of 0.940, and 99.1% of defects found across 93 full board photos. See [RESULTS.md](RESULTS.md).

## Quick start (Windows laptop)

1. Install 64-bit Python 3.10 to 3.14 if you do not have it (tick *Add python.exe to PATH*).
2. Download this repository (**Code → Download ZIP**) and unzip it. The trained models and 20 test boards are included.
3. Double-click `START_DEMO.bat`. The first start installs everything; later starts open the menu directly.

*AI/ML Bootcamp final project · Anzila Mansoor*

```
edgepcb-inspect/
├── docs/                            pictures for this page
├── notebooks/                       run these in Google Colab, in order
│   ├── 01_data_preparation.ipynb    download, convert, split, tile  (CPU, ~15 min)
│   ├── 02_training.ipynb            fine-tune YOLOv8n, evaluate     (T4 GPU, ~1–2 h)
│   └── 03_optimize_benchmark.ipynb  ONNX / INT8 / NCNN export + accuracy vs speed
├── START_DEMO.bat                   double-click to run the demo on a Windows laptop
├── RESULTS.md                       all scores
├── pi/                              the app: runs on a laptop or a Raspberry Pi
│   ├── models/                      trained models and 20 labelled test boards
│   ├── clean_boards/                three boards without defects
│   ├── demo.py                      menu for the laptop demo
│   ├── config_laptop.yaml           settings for the laptop demo
│   ├── edgepcb_utils.py             tiling, tiled detector, drawing, board-level metrics (shared with notebooks)
│   ├── inspector.py                 live inspection: camera → model → PASS/FAIL → log → ESP32
│   ├── benchmark.py                 speed + accuracy of every exported model on this device
│   ├── dashboard.py                 Streamlit dashboard over the inspection log
│   ├── db.py                        SQLite log (tables follow the proposal's ERD)
│   ├── config.yaml                  all settings
│   ├── setup_pi.sh                  one-time Pi setup
│   ├── requirements.txt             Raspberry Pi packages
│   └── requirements_laptop.txt      laptop packages (no PyTorch needed)
└── esp32/edgepcb_alert/edgepcb_alert.ino   PASS/FAIL lights + buzzer firmware
```

## Part 1 — Training in Google Colab

1. In Google Drive, open **Colab** (New → More → Google Colaboratory) and upload the three notebooks (File → Upload notebook).
2. **01_data_preparation** — Runtime: CPU is fine. Run all cells. It downloads PKU-Market-PCB from Kaggle and DeepPCB from GitHub, then saves `pcb_yolo.zip` to `My Drive/edgepcb/data/`.
   *If Kaggle asks you to sign in:* kaggle.com → Settings → Create New Token, then run `kagglehub.login()` in a cell.
3. **02_training** — Runtime → Change runtime type → **T4 GPU**. Run all cells. Checkpoints go to Drive, so if Colab disconnects, run the *Resume* cell. Output: test mAP per class, confusion matrix, board-level defect recall, and `edgepcb/models/yolov8n_best.pt`.
   *To compare model sizes:* set `MODEL = "yolov8s.pt"` and run again from *Training settings*.
4. **03_optimize_benchmark** — Run all cells. Exports ONNX FP32, ONNX INT8, TFLite INT8 and NCNN FP16, measures accuracy for each on the same test tiles, and saves `edgepcb/models/pi_models.zip` (models plus 20 labelled test boards).

Everything persistent lives in `My Drive/edgepcb/`: `results/` (CSV tables and charts), `runs/` (training runs), `mlruns/` (MLflow).

**MLflow UI** (optional): download the `edgepcb/mlruns` folder, then on your laptop run
`pip install mlflow` and `MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri ./mlruns`, and open http://127.0.0.1:5000.

## Part 2 — Raspberry Pi

Hardware: Raspberry Pi 4 (4 GB+) or Pi 5 with 64-bit Raspberry Pi OS, Pi Camera Module 3 or a USB webcam, and good, even lighting.

```bash
# copy the pi/ folder to the Pi (USB stick, scp or git), then:
cd pi
bash setup_pi.sh                       # installs everything (needs 64-bit OS and ~6 GB free)
source .venv/bin/activate

python inspector.py --source models/test_boards --headless --no-serial   # 1. test without a camera
python benchmark.py                                            # 2. Pi timings → results/pi_benchmark.md
python inspector.py                                            # 3. live: SPACE = inspect, Q = quit
python inspector.py --headless                                 #    same over SSH: press Enter to inspect
streamlit run dashboard.py --server.address 0.0.0.0            # 4. dashboard at http://<pi-ip>:8501
```

Change the model in `config.yaml` (`model:`); `best_int8.tflite` is the default. Lower `detection.fail_conf` to be stricter, raise it to reduce false FAILs.

**No Pi?** Use `START_DEMO.bat`, described in the quick start.

## Part 3 — ESP32-S3 alert (optional)

| ESP32-S3 pin | Connect to |
|---|---|
| GPIO 4 | 220 Ω → green LED (+), LED (−) → GND |
| GPIO 5 | 220 Ω → red LED (+), LED (−) → GND |
| GPIO 6 | active buzzer (+), buzzer (−) → GND |

Arduino IDE: install *esp32 by Espressif* in Boards Manager, choose **ESP32S3 Dev Module**, set **Tools → USB CDC On Boot → Enabled**, open `esp32/edgepcb_alert/edgepcb_alert.ino` and upload. Plug the ESP32 into the Pi by USB. `inspector.py` finds it on its own and sends `PASS`/`FAIL`. The board replies `ACK PASS`/`ACK FAIL`, which is logged as a delivered alert. To test it alone, open the Serial Monitor at 115200 baud and type `PING`.

## How it works

PCB defects are tiny: 10–40 px on a ~3000 px board photo. Shrinking the board to the model's 640 px input would erase them, so each board is cut into **overlapping 640 px tiles**. Training uses tiles, and inference runs on every tile, shifts the boxes back to board coordinates and merges duplicates with class-wise NMS. The same `edgepcb_utils.py` is used in training, evaluation and on the Pi, so tiling is identical everywhere.

- PKU photos are split **per board design** (2 designs test, 1 val, the rest train), so the PKU test boards are never seen in training. DeepPCB uses its official test list.
- `test` = all test tiles; `test_pku` = PKU colour photos only, which are closest to a real camera image.
- Board-level metrics: a predicted defect counts as found if it matches a labelled one of the same class with IoU ≥ 0.3. Defect boxes are tiny and hand-drawn, so 0.5 is too strict.

## Data sources

- PKU-Market-PCB (Peking University Open Lab on Human Robot Interaction), via Kaggle `akhatova/pcb-defects`
- DeepPCB, Tang et al., 2019, github.com/tangsanli5201/DeepPCB (MIT licence)

Test photos in `pi/models/test_boards` come from PKU-Market-PCB, and `pi/clean_boards` comes from DeepPCB. They are included for research and education only.

The model is based on [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics), which is licensed under AGPL-3.0.
