# SGU-EdgeNet v2.6 — Steel Strip Dual-Paradigm Edge QC Architecture

**Bharat AI-SoC Challenge 2026–27 (Problem Statement 5 — Manufacturing & Industry 4.0)**

## 1. Architecture
- **Shared Spatial Edge Gate:** 3x3 Scharr gradients + 5x5 Gaussian smoothing.
- **Runtime 1A (`EDEN-YOLO INT8`):** `models/yolov8n_neu_int8.onnx` (3.2 MB, ONNX Runtime, 2 threads) with logit-space ROI gating (alpha=0.7), crazing spectral disambiguation, per-class NMS (IoU=0.35), and IoMin > 0.65 nested-box suppression.
- **Runtime 1B (`TinyVAD-PQD`):** Zero-loop 4D-unfolded Multi-Scale Wavelet/DoG + Scharr detector with Diagonal Mahalanobis O(d), INT8 PQNN coreset (`models/tinyvad_memory_bank.npz`), and contour-filled thermal XAI heatmaps.
- **Runtime 2A (ExecuTorch Router):** `models/sgu_uncertainty_xnnpack.pte` (XNNPACK) driving 4-state triage (`NOMINAL_PASS`, `CONFIRMED_KNOWN_DEFECT`, `CONFIRMED_DEFECT_WITH_HITL_VERIFY`, `OPEN_SET_ZERO_DAY_ANOMALY`).
- **Runtime 2B (Neuro-Symbolic Llama 3.2 1B + OPC-UA):** Core-pinned worker thread, BPE-aligned prefix, `StopAtSentence` decoding, 0.0 ms bypass on clean strips, deterministic SOP/OPC-UA payloads, and SQLite/CSV logging (`http://127.0.0.1:8080`).

## 2. Verified Performance (Offline Linux CPU)
- **Vision Throughput:** 37.2 - 44.2 FPS (~17-20 ms YOLO + ~5-7 ms TinyVAD)
- **Llama 3.2 1B Advisory:** ~760 - 1257 ms TTFT, ~1.5 - 2.4 s total (0.0 ms on PASS)
- **16-Sample Validation:** 14 TP, 2 TN, 0.0% FPR, 0.0% FNR, F1 = 1.000, MCC = 1.000

## 3. Quick Start
1. `cd sgu_edgenet_steel && python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`
2. Configure offline Llama weights (`models/LLAMA_SETUP.md`).
3. Validate: `python src/validate_7_pillars.py`
4. Launch HMI: `python src/app_sgu_edgenet.py`
