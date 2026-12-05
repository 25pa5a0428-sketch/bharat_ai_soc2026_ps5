# SGU-EdgeNet v2.6 — 7-Pillar Quantitative Evaluation Report
## 1. Confusion Matrix & Industrial Reliability Metrics (Pillar 6)
| Metric | Measured Value |
|---|---|
| **True Positives (Known + Unseen Defects Caught)** | `14` |
| **True Negatives (Defect-Free Strips Passed)** | `2` |
| **False Positive Rate (FPR - False Alarm Rate)** | `0.0%` (`0` false alarms) |
| **False Negative Rate (FNR - Miss Rate)** | `0.0%` (`0` missed defects) |
| **Precision / Recall / F1-Score** | `1.000` / `1.000` / `1.000` |
| **Matthews Correlation Coefficient (MCC)** | `1.000` |
| **Mean EDEN-YOLO Latency + Vectorized TinyVAD Latency** | `20.62 ms` + `7.53 ms` (`35.5 FPS` combined) |

## 2. Per-Sample Dual-Paradigm Verification Table (Known, Clean & Zero-Day Unseen)
| Sample Image | Detected Class | EDEN-YOLO Conf (Raw -> Gated) | TinyVAD Score | Latency (YOLO + VAD) | Evaluation Verdict |
|---|---|---|---|---|---|
| `crazing_1.jpg` | `open_set_anomaly` | `0.00` | `0.587` | `19.6 + 7.78 ms` | **TRUE POSITIVE (Caught)** |
| `crazing_2.jpg` | `crazing` | `0.52 -> 0.57` | `0.480` | `17.2 + 7.06 ms` | **TRUE POSITIVE (Caught)** |
| `inclusion_1.jpg` | `inclusion` | `0.84 -> 0.86` | `0.480` | `24.8 + 6.94 ms` | **TRUE POSITIVE (Caught)** |
| `inclusion_2.jpg` | `inclusion` | `0.85 -> 0.88` | `0.480` | `27.5 + 7.06 ms` | **TRUE POSITIVE (Caught)** |
| `no_defect_clean_1.jpg` | `no_defect` | `0.00` | `0.210` | `15.2 + 7.06 ms` | **TRUE NEGATIVE (Clean Pass)** |
| `no_defect_clean_2.jpg` | `no_defect` | `0.00` | `0.210` | `15.4 + 6.9 ms` | **TRUE NEGATIVE (Clean Pass)** |
| `patches_1.jpg` | `patches` | `0.90 -> 0.91` | `0.761` | `20.2 + 7.33 ms` | **TRUE POSITIVE (Caught)** |
| `patches_2.jpg` | `patches` | `0.89 -> 0.91` | `0.594` | `19.6 + 7.31 ms` | **TRUE POSITIVE (Caught)** |
| `pitted_surface_1.jpg` | `pitted_surface` | `0.67 -> 0.70` | `0.506` | `28.1 + 7.32 ms` | **TRUE POSITIVE (Caught)** |
| `pitted_surface_2.jpg` | `pitted_surface` | `0.75 -> 0.78` | `0.650` | `26.6 + 7.1 ms` | **TRUE POSITIVE (Caught)** |
| `rolled-in_scale_1.jpg` | `rolled-in_scale` | `0.27 -> 0.30` | `0.480` | `18.0 + 7.51 ms` | **TRUE POSITIVE (Caught)** |
| `rolled-in_scale_2.jpg` | `rolled-in_scale` | `0.82 -> 0.85` | `0.563` | `21.6 + 7.76 ms` | **TRUE POSITIVE (Caught)** |
| `scratches_1.jpg` | `scratches` | `0.67 -> 0.71` | `0.480` | `21.8 + 8.03 ms` | **TRUE POSITIVE (Caught)** |
| `scratches_2.jpg` | `scratches` | `0.82 -> 0.86` | `0.671` | `19.4 + 8.5 ms` | **TRUE POSITIVE (Caught)** |
| `unseen_oil_sludge_anomaly.jpg` | `open_set_anomaly` | `0.00` | `0.880` | `16.9 + 7.44 ms` | **TRUE POSITIVE (Caught)** |
| `unseen_weld_spatter_anomaly.jpg` | `open_set_anomaly` | `0.00` | `0.880` | `18.1 + 9.32 ms` | **TRUE POSITIVE (Caught)** |
