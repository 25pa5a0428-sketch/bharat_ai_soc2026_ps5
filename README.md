# Dual-Application Industrial Edge Quality Control (Bharat AI-SoC 2026–27 — PS5)

**Bharat AI-SoC Challenge 2026–27 — Phase 1 Submission**  
**Theme:** Manufacturing & Industry 4.0 — Real-Time Industrial Defect Detection & Quality-Control Assistant

## Overview
To cover both discrete electronics assembly and continuous metal rolling under Problem Statement 5, this repository houses **two independent, 100% offline Edge AI quality-control architectures** documented in our Phase 1 Technical Report:

1. **Application 1 — PCB Defect Detection (NVIDIA Jetson Nano 4 GB, `aarch64`):** Air-gapped 10-class YOLO PCB inspection paired with an offline LoRA fine-tuned **TinyLlama-1.1B** repair advisor (`src/`, `outputs/`).
2. **Application 2 — Steel Strip Inspection via `SGU-EdgeNet v2.6` (Dual-Paradigm Edge Architecture):** Standalone steel surface inspection combining closed-set **EDEN-YOLO INT8** ($\alpha=0.7$), open-set zero-day **TinyVAD-PQD**, an **ExecuTorch XNNPACK (`.pte`)** uncertainty router, core-pinned neuro-symbolic **Llama-3.2-1B-Instruct**, and **OPC-UA** closed-loop telemetry (`sgu_edgenet_steel/`).

## Repository Structure
- `src/` — **[App 1: PCB]** Stage 1 YOLO inference (`run_batch.py`), Stage 2 offline LLM advisor (`run_llama_advisor.py`), and end-to-end offline launcher (`run_full_pipeline.sh`)
- `outputs/` — **[App 1: PCB]** Annotated inspection output (`out_1.jpg`), structured detection log (`detections.csv`), and offline repair guidance (`repair_guidance.txt` / `.json`)
- `requirements.txt` — **[App 1: PCB]** Python dependencies
- `sgu_edgenet_steel/` — **[App 2: Steel `SGU-EdgeNet v2.6`]** Isolated source code (`src/`), quantized ONNX + ExecuTorch `.pte` + TinyVAD memory bank (`models/`), 16 test samples (`test_samples/`), Pillar 6 report & CSV audit log (`results/`), and dedicated `README.md`
- `docs/` — Shared Phase 1 Technical Report PDF covering both pipelines

## Application 1: PCB Defect Detection (Edge Execution Proof — 100% Offline)
- **Pipeline:** OpenCV `640x640` preprocessing -> 10-class PyTorch YOLO (`train_10class/weights/best.pt`) -> class-aware `nms_torch` (`IoU = 0.45`) -> offline LoRA fine-tuned **TinyLlama-1.1B** repair guidance (`detections.csv`, `repair_guidance.txt/.json`).
- **Hardware:** NVIDIA Jetson Nano 4 GB (VVDN Carrier Board, Arm Cortex-A57 `aarch64`), 128 GB NVMe SSD, Ubuntu 18.04 (L4T R32.7.6) + ARM64 Python 3.11 Docker runtime
- **Network Isolation:** Verified with `ping 8.8.8.8` -> `Network is unreachable`

![Annotated PCB Output](outputs/out_1.jpg)

## Application 2: Steel Strip Inspection — `SGU-EdgeNet v2.6`
Full architecture details and setup instructions live in [`sgu_edgenet_steel/README.md`](sgu_edgenet_steel/README.md).

- **Dual-Paradigm Vision:** Logit-space Scharr-gated `EDEN-YOLO INT8` (`3.2 MB` ONNX, 2 threads, `IoMin > 0.65` nested-box suppression) + zero-loop vectorized `TinyVAD-PQD` (Diagonal Mahalanobis $O(d)$ + INT8 PQNN coreset) with contour-filled thermal XAI heatmaps to catch zero-day unseen anomalies.
- **ExecuTorch Routing & Neuro-Symbolic LLM:** `sgu_uncertainty_xnnpack.pte` (`XnnpackPartitioner`) performs calibrated 4-state triage (`NOMINAL_PASS`, `CONFIRMED_KNOWN_DEFECT`, `CONFIRMED_DEFECT_WITH_HITL_VERIFY`, `OPEN_SET_ZERO_DAY_ANOMALY`), bypassing `Llama-3.2-1B-Instruct` in `0.0 ms` on clean strips and emitting deterministic OPC-UA PLC payloads + SQLite/CSV logs (`http://127.0.0.1:8080`).
- **Verified Metrics (Offline Linux CPU):** `14 TP`, `2 TN`, `0.0% FPR`, `0.0% FNR`, `Precision/Recall/F1 = 1.000`, `MCC = 1.000` across 16 known, clean, and unseen samples ([`SGU_V2_EVALUATION_REPORT.md`](sgu_edgenet_steel/results/SGU_V2_EVALUATION_REPORT.md)); `35.5 FPS` batch / `37.2–44.2 FPS` live HMI; `~760–1257 ms` Llama TTFT (`1.5–2.4 s` total); `TorchAO` quantization ablation (`FP32` vs `8da8w` vs `Int8WO`) included in `src/benchmark_torchao_llama.py`.
### Visual Verification (`SGU-EdgeNet v2.6` Live Offline HMI)

**1. Nominal Pass & 0.0 ms ExecuTorch Bypass (`SGU-0024` | `no_defect_clean_1.jpg`):** `44.2 FPS` (`17.3 ms` YOLO + `5.31 ms` TinyVAD), `TinyVAD = 0.05`, `Uncertainty = 3.2%`, `Llama = 0ms | BYPASSED`, `OPC-UA = PASS_RELEASE`.

![SGU-EdgeNet v2.6 Nominal Pass HMI](sgu_edgenet_steel/results/sgu_v2_6_nominal_pass.png)

**2. Confirmed Critical Defect & Neuro-Symbolic Advisory (`SGU-0033` | `scratches_1.jpg`):** `37.2 FPS` (`19.5 ms` YOLO + `7.38 ms` TinyVAD), Logit-Space Gated `EDEN-YOLO 67% -> 71%`, `TinyVAD = 0.48`, `Uncertainty = 45.9%`, `Llama TTFT = 1256.6 ms` (`2.08 s` total), `OPC-UA = FLAG_MAINTENANCE`.

![SGU-EdgeNet v2.6 Scratches Defect HMI](sgu_edgenet_steel/results/sgu_v2_6_scratches_defect.png)
## Architectural Comparison

| Dimension | Application 1: PCB Defect Detection | Application 2: Steel Strip (`SGU-EdgeNet v2.6`) |
|---|---|---|
| **Folder** | `src/`, `outputs/` | `sgu_edgenet_steel/` |
| **Domain** | Printed Circuit Boards (10 classes) | Hot-Rolled Steel (6 NEU-DET + Zero-Day Unseen) |
| **Vision Stack** | PyTorch YOLO (`best.pt`, `nms_torch`) | ONNX INT8 (`3.2 MB`) + Vectorized `TinyVAD-PQD` |
| **Edge Routing & LLM** | LoRA `TinyLlama-1.1B` (sequential) | **ExecuTorch (`.pte`)** + Core-Pinned **Llama-3.2-1B** (async) |
| **Clean-Part Optimization** | Standard pass | `0.0 ms` ExecuTorch LLM Bypass on `NOMINAL_PASS` |
| **Hardware / Outputs** | Jetson Nano 4 GB (`aarch64`), `detections.csv`, JPGs | Offline Linux CPU (`35.5–44.2 FPS`), XAI HMI, OPC-UA, SQLite/CSV |

## Quick Start
- **Application 1 (PCB):** `pip install -r requirements.txt && bash src/run_full_pipeline.sh`
- **Application 2 (Steel `SGU-EdgeNet v2.6`):** Follow [`sgu_edgenet_steel/models/LLAMA_SETUP.md`](sgu_edgenet_steel/models/LLAMA_SETUP.md), then run `cd sgu_edgenet_steel && pip install -r requirements.txt && python src/validate_7_pillars.py && python src/app_sgu_edgenet.py`

## Deliverables
- **Technical Report:** See [`docs/`](docs/)
- **Demonstration Video:** YOUR_DEMO_VIDEO_LINK
- **Team:** T. Sravan Kumar, Teammate Name
