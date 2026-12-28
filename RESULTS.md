# EdgePCB-Inspect: results

Run on 25 December 2026 in Google Colab (Tesla T4). Model: YOLOv8n, fine-tuned from COCO weights.

## Data

| Split | Board images |
|---|---|
| Train | 1,390 |
| Validation | 210 |
| Test | 593 |

PKU-Market-PCB is split by board design: designs 06 and 10 are test only, 05 is validation only, and the rest are for training. DeepPCB uses its official test list. Training used 5,360 tiles of 640 px.

## Training

Stopped early at epoch 72 of 100. The best version, from epoch 52, was kept.

## Test accuracy

| Test set | Precision | Recall | mAP50 | mAP50-95 |
|---|---|---|---|---|
| All test tiles | 0.942 | 0.928 | 0.957 | 0.619 |
| PKU only (two unseen board designs) | 0.916 | 0.939 | 0.940 | 0.463 |

## By defect type (all test tiles)

| Defect | AP50 | AP50-95 |
|---|---|---|
| Missing hole | 0.991 | 0.695 |
| Spurious copper | 0.983 | 0.737 |
| Mouse bite | 0.975 | 0.605 |
| Open circuit | 0.965 | 0.572 |
| Spur | 0.954 | 0.596 |
| Short | 0.877 | 0.510 |

## Full boards (93 PKU photos, 20 tiles each)

| Defect recall | Precision | Time per board (Colab GPU) |
|---|---|---|
| 0.991 | 0.746 | 262 ms |

Measured at a 0.25 confidence cutoff, counting a match at IoU 0.3 or higher. About 1 in 4 flags is a false alarm.

## Exported models (PKU test tiles, Colab CPU)

| Model | Size | mAP50 | mAP50-95 | Time per tile |
|---|---|---|---|---|
| PyTorch FP32 | 6.5 MB | 0.940 | 0.463 | 146.7 ms |
| ONNX FP32 | 12.8 MB | 0.937 | 0.448 | 110.0 ms |
| NCNN FP16 | 6.4 MB | 0.937 | 0.448 | 120.0 ms |
| TFLite INT8 | 3.6 MB | 0.926 | 0.439 | 141.9 ms |
| ONNX INT8 | 3.6 MB | 0.916 | 0.392 | 198.1 ms |

Colab CPU times do not predict Raspberry Pi speed.

## Next steps

- Run and time the models on a Raspberry Pi with `pi/benchmark.py`
- Reduce false alarms by choosing the confidence cutoff on the validation set
- More training examples of shorts, the weakest class

## Where the files are (Google Drive, `My Drive/edgepcb/`)

- `results/`: all tables, charts and annotated boards
- `models/yolov8n_best.pt`: trained model
- `models/pi_models.zip`: exported models and test boards for the Pi
- `runs/yolov8n/`: training curves and confusion matrix
