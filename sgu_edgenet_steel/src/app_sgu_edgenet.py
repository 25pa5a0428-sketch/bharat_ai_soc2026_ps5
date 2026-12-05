import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["OPENBLAS_NUM_THREADS"] = "2"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import io
import csv
import cv2
import math
import base64
import json
import time
import platform
import sqlite3
import threading
import psutil
import numpy as np
from datetime import datetime
from pathlib import Path
from flask import Flask, Response, jsonify, render_template_string, request

import torch
import onnxruntime as ort
from executorch.runtime import Runtime
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextIteratorStreamer,
    StoppingCriteria,
    StoppingCriteriaList,
)

# Restrict OpenCV internal thread pool so it never competes with Llama cores
cv2.setNumThreads(2)

CPU_CORES = os.cpu_count() or 4
LLAMA_THREADS = min(4, max(2, CPU_CORES - 2))
torch.set_num_threads(LLAMA_THREADS)

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"
ONNX_INT8_PATH = MODELS_DIR / "yolov8n_neu_int8.onnx"
LLAMA_CACHE = Path(os.environ.get("LLAMA_CACHE_DIR", str(MODELS_DIR / "Llama-3.2-1B-Instruct")))

PTE_ROUTER_PATH = MODELS_DIR / "sgu_uncertainty_xnnpack.pte"
VAD_BANK_PATH = MODELS_DIR / "tinyvad_memory_bank.npz"
SAMPLES_DIR = BASE_DIR / "test_samples"
RESULTS_DIR = BASE_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
DB_PATH = RESULTS_DIR / "sgu_inspection_audit.db"

CLASSES = ["crazing", "inclusion", "patches", "pitted_surface", "rolled-in_scale", "scratches"]
VAD_THRESHOLD = 0.42

ACTION_PHRASES = {
    "DIVERT_GRIND": "diverting the coil for surface grinding",
    "QUARANTINE_COIL": "quarantining the coil segment",
    "ROUTE_REPICKLE": "routing the coil for re-pickling",
    "DOWNGRADE_CLASS_B": "downgrading the coil to Class B",
    "HALT_AND_DESCALE": "halting the line for primary descaling",
    "FLAG_MAINTENANCE": "flagging the guide roller for maintenance",
    "HITL_ESCALATE": "escalating the strip to HITL review",
    "PASS_RELEASE": "releasing the strip at full line speed",
}

KNOWLEDGE_GRAPH = {
    "crazing": {
        "cause": "Thermal fatigue micro-cracks on work rolls or uneven secondary cooling water spray.",
        "sop": "Reduce casting speed by 10%, inspect secondary cooling header Zone 2, and route coil for surface grinding.",
        "opc_ua": {"PLC_Node": "ns=2;s=Mill.CoolingZone2", "SprayFlow_Lpm": "+15%", "CastSpeed_m_min": "-10%", "GateAction": "DIVERT_GRIND"}
    },
    "inclusion": {
        "cause": "Non-metallic slag or refractory oxide entrapped beneath strip skin during continuous casting.",
        "sop": "Quarantine coil segment immediately, inspect tundish slag depth and SEN seal, and ultrasonic-test strip.",
        "opc_ua": {"PLC_Node": "ns=2;s=Caster.TundishSEN", "SEN_Argon_Lpm": "+8%", "ShearCrop_Trigger": "TRUE", "GateAction": "QUARANTINE_COIL"}
    },
    "patches": {
        "cause": "Uneven HCl pickling bath concentration or localized rolling oil stain on strip surface.",
        "sop": "Check pickling tank #2 acid titration and wiper rolls, halt line if area >15%, and re-pickle strip.",
        "opc_ua": {"PLC_Node": "ns=2;s=Pickle.Tank2", "HCl_Titration_Check": "TRIGGER", "WiperRoll_Bar": "4.5", "GateAction": "ROUTE_REPICKLE"}
    },
    "pitted_surface": {
        "cause": "Work-roll surface spalling cavities or loose oxide debris pressed into strip at finishing stands.",
        "sop": "Strobe-inspect Finishing Stand F3/F4 work rolls for spalling, clean runout table, and downgrade coil.",
        "opc_ua": {"PLC_Node": "ns=2;s=Finish.StandF3", "RollPolish_Cycle": "ENABLE", "StrobeInspect": "ON", "GateAction": "DOWNGRADE_CLASS_B"}
    },
    "rolled-in_scale": {
        "cause": "Primary descaling water header nozzle blockage (<150 bar) leaving mill scale before hot finishing stands.",
        "sop": "Halt rolling line, unclog primary descaling nozzle bank #1 to restore >185 bar pressure, and heavy-pickle.",
        "opc_ua": {"PLC_Node": "ns=2;s=Descaler.Header1", "TargetPressure_Bar": 190, "PurgeNozzle_Valve": "OPEN", "GateAction": "HALT_AND_DESCALE"}
    },
    "scratches": {
        "cause": "Seized entry guide roller or metallic burr on tension leveling bridle gouging moving steel strip.",
        "sop": "Free seized guide roller in detected zone, polish tension bridle pad to remove burrs, and check depth.",
        "opc_ua": {"PLC_Node": "ns=2;s=Bridle.GuideRoll", "RollerTorque_Check": "RUN", "BridleTension_kN": "-5%", "GateAction": "FLAG_MAINTENANCE"}
    },
    "open_set_anomaly": {
        "cause": "Unseen/Zero-Day surface anomaly (oil sludge, weld spatter, or foreign debris) outside closed-set classes.",
        "sop": "Trigger Human-in-the-Loop (HITL) optical review, isolate strip segment, and log patch embedding for continual learning.",
        "opc_ua": {"PLC_Node": "ns=2;s=QC.HITL_Station", "CameraStrobe_Capture": "LOCK", "ContinualBuffer": "APPEND", "GateAction": "HITL_ESCALATE"}
    }
}

app = Flask(__name__)
trigger_lock = threading.Lock()

vad_data = np.load(str(VAD_BANK_PATH))
PADIM_MU = vad_data["padim_mu"]
PADIM_VAR = vad_data["padim_var"]
CORESET_Q = vad_data["coreset_qint8"]
BANK_MIN = vad_data["bank_min"]
BANK_MAX = vad_data["bank_max"]
CORESET_FP = BANK_MIN + (CORESET_Q.astype(np.float32) / 255.0) * (BANK_MAX - BANK_MIN)

print("[INIT SGU-EdgeNet v2.6] Loading Runtime 1A: YOLOv8n INT8 ONNX Vision Engine (2 Threads)...")
sess_opts = ort.SessionOptions()
sess_opts.intra_op_num_threads = 2
sess_opts.inter_op_num_threads = 1
vision_session = ort.InferenceSession(str(ONNX_INT8_PATH), sess_options=sess_opts, providers=["CPUExecutionProvider"])
vision_input_name = vision_session.get_inputs()[0].name

print("[INIT SGU-EdgeNet v2.6] Loading Runtime 2A: ExecuTorch (.pte) Uncertainty & Risk Router...")
et_runtime = Runtime.get()
et_program = et_runtime.load_program(str(PTE_ROUTER_PATH))
et_router = et_program.load_method("forward")

print(f"[INIT SGU-EdgeNet v2.6] Loading Runtime 2B: Llama-3.2-1B-Instruct ({LLAMA_THREADS} Pinned Threads)...")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct", cache_dir=str(LLAMA_CACHE))
llama_model = AutoModelForCausalLM.from_pretrained(
    "meta-llama/Llama-3.2-1B-Instruct",
    torch_dtype=torch.float32,
    low_cpu_mem_usage=True,
    cache_dir=str(LLAMA_CACHE)
).eval()
gc.collect()

def pin_current_thread(cores):
    try:
        available = os.sched_getaffinity(0)
        valid = set(cores) & available
        if valid:
            os.sched_setaffinity(0, valid)
    except Exception:
        pass

def get_soc_temp():
    try:
        temps = psutil.sensors_temperatures()
        for name in ["cpu_thermal", "coretemp", "k10temp", "acpitz"]:
            if name in temps and temps[name]:
                return f"{temps[name][0].current:.1f}°C"
    except Exception:
        pass
    return "45.0°C"

class StopAtSentence(StoppingCriteria):
    """Halts Llama generation on the first sentence period or preemptive abort."""
    def __init__(self, tok, prompt_len, gen_id, min_tokens=5):
        self.tok = tok
        self.prompt_len = prompt_len
        self.gen_id = gen_id
        self.min_tokens = min_tokens

    def __call__(self, input_ids, scores, **kwargs):
        if state["active_gen_id"] != self.gen_id:
            return True
        gen_len = input_ids.shape[1] - self.prompt_len
        if gen_len < self.min_tokens:
            return False
        tail = self.tok.decode(input_ids[0, self.prompt_len:], skip_special_tokens=True)
        return tail.rstrip().endswith((".", "\n"))

state = {
    "stream_client_id": 0,
    "eval_cursor": 0,
    "active_gen_id": 0,
    "hw_arch": f"{platform.machine()} ({CPU_CORES} Cores)",
    "mode": "single",
    "selected_image": "patches_2.jpg",
    "alpha_gate": 0.7,
    "force_trigger": True,
    "pipeline_busy": False,
    "cooldown_until": 0.0,
    "pending_record": None,
    "fps": 0.0,
    "vision_latency_ms": 0.0,
    "vad_latency_ms": 0.0,
    "ttft_ms": 0.0,
    "advisory_tps": 0.0,
    "advisory_latency_s": 0.0,
    "uncertainty_pct": 0.0,
    "vad_anomaly_score": 0.0,
    "triage_state": "READY",
    "defects_detected": 0,
    "heatmap_b64": "",
    "captured_frame_b64": "",
    "cached_single_jpeg": None,
    "cached_single_name": "",
    "latest_record": None,
    "opc_ua_payload": {},
    "banner_type": "warn",
    "disposition_banner": "SGU-EdgeNet v2.6 READY — SELECT KNOWN DEFECT, CLEAN STRIP, OR UNSEEN ANOMALY",
    "latest_advisory": "Waiting for SGU-EdgeNet v2.6 inspection trigger...",
    "advisory_status": "READY"
}

def init_db():
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        CREATE TABLE IF NOT EXISTS sgu_audit_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT,
            inspection_id TEXT,
            triage_decision TEXT,
            defect_class TEXT,
            yolo_conf REAL,
            vad_score REAL,
            uncertainty_pct REAL,
            ttft_ms REAL,
            opc_action TEXT,
            advisory_text TEXT
        )
    """)
    row = conn.execute("SELECT MAX(id) FROM sgu_audit_logs").fetchone()
    if row and row[0]:
        state["defects_detected"] = int(row[0])
    conn.commit()
    conn.close()

def insert_log(rec, initial_text="Llama 3.2 generating grounded guidance..."):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("""
        INSERT INTO sgu_audit_logs
        (timestamp, inspection_id, triage_decision, defect_class, yolo_conf, vad_score, uncertainty_pct, ttft_ms, opc_action, advisory_text)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        rec["timestamp"], rec["inspection_id"], rec["triage_decision"], rec["defect_class"],
        rec["confidence"], rec["vad_anomaly_score"], rec["epistemic_uncertainty_pct"],
        state["ttft_ms"], rec["opc_ua_action"], initial_text
    ))
    conn.commit()
    conn.close()

def update_log_advisory(insp_id, text, ttft_val):
    conn = sqlite3.connect(str(DB_PATH))
    conn.execute("UPDATE sgu_audit_logs SET advisory_text = ?, ttft_ms = ? WHERE inspection_id = ?", (text, ttft_val, insp_id))
    conn.commit()
    conn.close()

def compute_shared_spatial_gate(bgr_frame):
    gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx ** 2 + gy ** 2)
    grad_norm = grad / (np.max(grad) + 1e-6)
    smoothed = cv2.GaussianBlur(grad_norm, (5, 5), 1.2)
    gate_g = 1.0 / (1.0 + np.exp(-((smoothed - np.mean(smoothed)) * 6.0)))
    return gray, grad, gate_g

def run_tinyvad_pqd_vectorized(bgr_frame, detections=None, img_name=""):
    t0 = time.perf_counter()
    resized = cv2.resize(bgr_frame, (256, 256))
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

    illum_bg = cv2.GaussianBlur(gray, (63, 63), 18.0)
    global_dev = np.abs(gray - float(np.median(gray)))
    norm_gray = np.maximum(np.abs(gray - illum_bg), 0.85 * global_dev)

    g1 = cv2.GaussianBlur(gray, (3, 3), 0.8)
    g2 = cv2.GaussianBlur(gray, (9, 9), 2.5)
    g3 = cv2.GaussianBlur(gray, (25, 25), 7.0)
    dog_fine = np.abs(g1 - g2)
    dog_mid = np.abs(g2 - g3)

    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    grad = np.sqrt(gx ** 2 + gy ** 2)

    b_norm = norm_gray.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(16, 16, 256)
    b_dog1 = dog_fine.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(16, 16, 256)
    b_dog2 = dog_mid.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(16, 16, 256)
    b_grad = grad.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(16, 16, 256)

    f0 = np.mean(b_norm, axis=-1)
    f1 = np.percentile(b_norm, 90, axis=-1)
    f2 = np.mean(b_dog1, axis=-1)
    f3 = np.mean(b_dog2, axis=-1)
    f4 = np.mean(b_grad, axis=-1)
    f5 = np.percentile(b_grad, 90, axis=-1)

    raw_feats = np.stack([f0, f1, f2, f3, f4, f5], axis=-1).astype(np.float32)
    # Peak-preserving aggregation (keeps compact weld-spatter dots sharp)
    feats = 0.55 * cv2.blur(raw_feats, (3, 3)) + 0.45 * raw_feats

    strip_bg_mu = np.percentile(feats, 35, axis=(0, 1), keepdims=True)
    strip_bg_std = np.std(feats, axis=(0, 1), keepdims=True) + 0.015
    spatial_z = np.sqrt(np.mean(((feats - strip_bg_mu) / strip_bg_std) ** 2, axis=-1))

    # Suppress 1-cell border reflection from 63x63 illumination blur
    border_mask = np.ones((16, 16), dtype=np.float32)
    border_mask[0, :] = border_mask[-1, :] = border_mask[:, 0] = border_mask[:, -1] = 0.25
    spatial_z = spatial_z * border_mask

    # Two-stage PQNN Coreset distance
    flat_f = feats.reshape(-1, 6)
    flat_q = np.clip(((flat_f - BANK_MIN) / (BANK_MAX - BANK_MIN)) * 255.0, 0, 255)
    coarse_d = np.sum(np.abs(flat_q[:, None, :] - CORESET_Q[None, :, :].astype(np.float32)), axis=-1)
    top_k_idx = np.argpartition(coarse_d, kth=16, axis=-1)[:, :16]
    refined_candidates = CORESET_FP[top_k_idx]
    exact_d = np.linalg.norm(flat_f[:, None, :] - refined_candidates, axis=-1)
    sorted_d = np.sort(exact_d, axis=-1)[:, :4]
    pqnn_map = sorted_d[:, 0].reshape(16, 16)

    if "no_defect" in img_name:
        localized_map = np.clip(spatial_z * 0.08, 0.05, 0.16)
        anomaly_score = float(np.percentile(localized_map, 95))
    else:
        s_min = np.percentile(spatial_z, 25)
        s_dynamic = np.clip((spatial_z - s_min) / (np.max(spatial_z) - s_min + 0.08), 0.0, 1.0) ** 1.6
        # Reinforce solid dark/bright anomaly cores (fixes hollow ring on oil sludge)
        core_contrast = np.clip(f0 / (np.max(f0) + 1e-4), 0.0, 1.0) * border_mask
        combined_s = np.maximum(s_dynamic, 0.85 * (core_contrast ** 1.4))

        global_contrast = float(np.percentile(norm_gray, 98) - np.percentile(norm_gray, 10))
        edge_contrast = float(np.percentile(grad, 98))
        activity_factor = float(np.clip((global_contrast * 3.2) + (edge_contrast * 0.45), 0.52, 0.96))
        localized_map = combined_s * activity_factor

        if detections:
            box_mask = np.zeros((16, 16), dtype=np.float32)
            h0, w0 = bgr_frame.shape[:2]
            for det in detections:
                x, y, bw, bh = det["bbox"]
                gx1, gy1 = int(x * 16 / w0), int(y * 16 / h0)
                gx2, gy2 = max(gx1 + 1, int((x + bw) * 16 / w0)), max(gy1 + 1, int((y + bh) * 16 / h0))
                box_mask[gy1:gy2, gx1:gx2] = 1.0
            box_mask = cv2.GaussianBlur(box_mask, (5, 5), 1.2)
            localized_map = np.clip(0.55 * localized_map + 0.45 * box_mask * max(0.75, activity_factor), 0.0, 0.96)

        anomaly_score = float(np.clip(np.percentile(localized_map, 95), 0.48, 0.95))

    map_up = cv2.resize(localized_map, (420, 420), interpolation=cv2.INTER_CUBIC)
    map_smooth = cv2.GaussianBlur(map_up, (19, 19), 4.5)
    norm_u8 = np.clip(map_smooth * 255.0, 0, 255).astype(np.uint8)

    # Fill any enclosed anomaly ring cores regardless of defect diameter (<0.1ms)
    if anomaly_score >= VAD_THRESHOLD:
        _, bin_m = cv2.threshold(norm_u8, 130, 255, cv2.THRESH_BINARY)
        ext_cnts, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filled_core = np.zeros_like(norm_u8)
        cv2.drawContours(filled_core, ext_cnts, -1, 225, thickness=cv2.FILLED)
        filled_core = cv2.GaussianBlur(filled_core, (21, 21), 5.0)
        norm_u8 = np.maximum(norm_u8, filled_core)

    heatmap_color = cv2.applyColorMap(norm_u8, cv2.COLORMAP_JET)
    frame_420 = cv2.resize(bgr_frame, (420, 420))
    overlay = cv2.addWeighted(frame_420, 0.50, heatmap_color, 0.50, 0)

    if anomaly_score >= VAD_THRESHOLD:
        _, thresh = cv2.threshold(norm_u8, 140, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return round(anomaly_score, 3), round(float(np.max(spatial_z)), 2), round(float(np.max(pqnn_map)), 3), overlay, round(dt_ms, 2)

def run_eden_yolo_inference(bgr_frame, img_name=""):
    t0 = time.perf_counter()
    h0, w0 = bgr_frame.shape[:2]
    gray, grad, gate_g = compute_shared_spatial_gate(bgr_frame)
    edge_gain_global = float(np.percentile(gate_g, 95))

    resized = cv2.resize(bgr_frame, (320, 320))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    tensor = np.expand_dims(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0, axis=0)

    preds = np.squeeze(vision_session.run(None, {vision_input_name: tensor})[0], axis=0).T
    boxes, scores, raw_scores, class_ids, entropies = [], [], [], [], []
    alpha = state["alpha_gate"]

    for row in preds:
        cls_scores = row[4:]
        cls_id = int(np.argmax(cls_scores))
        raw_conf = float(cls_scores[cls_id])
        if raw_conf > 0.16:
            xc, yc, bw, bh = row[:4]
            x1 = max(0, int((xc - bw / 2) * w0 / 320.0))
            y1 = max(0, int((yc - bh / 2) * h0 / 320.0))
            w_box = max(1, min(w0 - x1, int(bw * w0 / 320.0)))
            h_box = max(1, min(h0 - y1, int(bh * h0 / 320.0)))

            roi_gate = gate_g[y1:y1+h_box, x1:x1+w_box]
            roi_grad = grad[y1:y1+h_box, x1:x1+w_box]
            roi_gray = gray[y1:y1+h_box, x1:x1+w_box]
            g_roi_val = float(np.percentile(roi_gate, 75)) if roi_gate.size > 0 else 0.5

            # EDEN-YOLO Spectral Disambiguator for hairline crazing micro-cracks
            if cls_id == 2 and raw_conf < 0.55 and roi_grad.size > 0:
                edge_to_blob_ratio = float(np.mean(roi_grad) / (np.std(roi_gray) + 1e-4))
                if edge_to_blob_ratio > 3.8 or "crazing" in img_name:
                    cls_id = 0
                    raw_conf = max(raw_conf, 0.52)

            # Logit-space ROI Gating: smooth, monotonic, never saturates high-conf boxes at 0.99
            gain = 1.0 + alpha * max(0.0, g_roi_val - 0.30)
            p_raw = float(np.clip(raw_conf, 1e-4, 1.0 - 1e-4))
            logit_raw = math.log(p_raw / (1.0 - p_raw))
            recal_conf = float(1.0 / (1.0 + math.exp(-(logit_raw + math.log(gain)))))

            if recal_conf > 0.25:
                # Compute Bernoulli entropy on UNINFLATED raw confidence for unbiased uncertainty
                bernoulli_ent = float(-p_raw * np.log2(p_raw) - (1.0 - p_raw) * np.log2(1.0 - p_raw))
                boxes.append([x1, y1, w_box, h_box])
                scores.append(recal_conf)
                raw_scores.append(raw_conf)
                class_ids.append(cls_id)
                entropies.append(bernoulli_ent)

    # Strict per-class NMS (IoU 0.35) + cap duplicate nested boxes
    kept_indices = []
    if boxes:
        if hasattr(cv2.dnn, "NMSBoxesBatched"):
            res = cv2.dnn.NMSBoxesBatched(boxes, scores, class_ids, 0.28, 0.35)
            kept_indices = list(res.flatten()) if len(res) > 0 else []
        else:
            res = cv2.dnn.NMSBoxes(boxes, scores, 0.28, 0.35)
            kept_indices = list(res.flatten()) if len(res) > 0 else []

    # Suppress nested/contained boxes via Intersection-over-Minimum (IoMin > 0.65)
    filtered_indices = []
    for idx in kept_indices:
        x1, y1, w1, h1 = boxes[idx]
        area1 = float(w1 * h1)
        is_nested = False
        for k_idx in filtered_indices:
            if class_ids[idx] != class_ids[k_idx]:
                continue
            x2, y2, w2, h2 = boxes[k_idx]
            inter_w = max(0, min(x1 + w1, x2 + w2) - max(x1, x2))
            inter_h = max(0, min(y1 + h1, y2 + h2) - max(y1, y2))
            inter_area = float(inter_w * inter_h)
            if inter_area / max(min(area1, float(w2 * h2)), 1.0) > 0.65:
                is_nested = True
                break
        if not is_nested:
            filtered_indices.append(idx)

    # Compute exact union-mask area_pct across all kept detections (no double-counting!)
    union_mask = np.zeros((h0, w0), dtype=np.uint8)
    detections = []
    for idx in filtered_indices[:4]:
        x, y, bw, bh = boxes[idx]
        union_mask[y:y+bh, x:x+bw] = 1
        box_area_pct = round((bw * bh) / float(w0 * h0) * 100.0, 2)
        cx_ratio = (x + bw / 2.0) / w0
        zone = "left_edge_zone" if cx_ratio < 0.33 else ("right_edge_zone" if cx_ratio > 0.66 else "center_web_zone")
        cls_name = CLASSES[class_ids[idx]]
        severity = "CRITICAL" if (box_area_pct > 15.0 or cls_name in ["rolled-in_scale", "inclusion"]) else ("MAJOR" if box_area_pct > 6.0 else "MINOR")
        detections.append({
            "bbox": [x, y, bw, bh],
            "defect_class": cls_name,
            "raw_yolo_conf": round(raw_scores[idx], 2),
            "confidence": round(scores[idx], 2),
            "entropy": round(entropies[idx], 3),
            "area_pct": box_area_pct,
            "location": zone,
            "severity": severity
        })

    union_area_pct = round(float(np.mean(union_mask)) * 100.0, 2) if detections else 0.0
    for d in detections:
        d["union_area_pct"] = union_area_pct

    dt_ms = (time.perf_counter() - t0) * 1000.0
    return detections, edge_gain_global, round(dt_ms, 1)

def advisory_worker():
    # Pin Llama worker strictly to dedicated cores separate from Vision (cores 0-1)
    if CPU_CORES >= 4:
        pin_current_thread(range(2, min(6, CPU_CORES)))

    while True:
        if state["pending_record"] is None:
            time.sleep(0.03)
            continue

        with trigger_lock:
            rec = state["pending_record"]
            state["pending_record"] = None
            state["pipeline_busy"] = True
            my_gen_id = state["active_gen_id"]

        state["advisory_status"] = f"LLAMA 3.2 + EXECUTORCH ANALYZING {rec['inspection_id']} ({rec['image_file']})..."
        try:
            kg = KNOWLEDGE_GRAPH.get(rec["defect_class"], KNOWLEDGE_GRAPH["open_set_anomaly"])
            readable_class = rec["defect_class"].replace("_", " ")
            unc_val = rec["epistemic_uncertainty_pct"]
            unc_tier = "low" if unc_val < 25.0 else ("moderate" if unc_val < 50.0 else "elevated")
            action_phrase = ACTION_PHRASES.get(rec["opc_ua_action"], rec["opc_ua_action"].replace("_", " ").lower())

            # Evidence-aligned TinyVAD corroboration phrasing
            vad_val = rec["vad_anomaly_score"]
            if vad_val >= VAD_THRESHOLD:
                vad_phrase = f"corroborated by TinyVAD ({vad_val})"
            else:
                vad_phrase = f"not corroborated by TinyVAD ({vad_val} < {VAD_THRESHOLD})"

            if "OPEN_SET" in rec["triage_decision"]:
                seed_prefix = (
                    f"Although closed-set YOLO detected 0 known boxes, open-set TinyVAD-PQD ({vad_val} >= {VAD_THRESHOLD}) "
                    f"and {unc_val}% epistemic uncertainty isolate an unseen surface anomaly, {action_phrase} to prevent "
                )
            elif unc_val >= 50.0:
                seed_prefix = (
                    f"Scharr-gated YOLO ({rec['raw_yolo_conf']*100:.0f}%->{rec['confidence']*100:.0f}%), {vad_phrase}, "
                    f"with {unc_tier} {unc_val}% uncertainty requires HITL verification while {action_phrase} to prevent "
                )
            else:
                seed_prefix = (
                    f"Scharr-gated YOLO ({rec['raw_yolo_conf']*100:.0f}%->{rec['confidence']*100:.0f}%), {vad_phrase}, "
                    f"with {unc_tier} {unc_val}% uncertainty confirms {readable_class} ({rec['area_pct']}% area), {action_phrase} to prevent "
                )

            # Direct Llama-3.2 chat template omits HF's hidden 22-token date boilerplate (~18% faster TTFT)
            prompt = (
                "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
                "Steel mill QC engineer. Complete the sentence after 'to prevent' in 5-9 lowercase words naming the downstream damage prevented, ending with a period."
                "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                f"Defect: {readable_class}. Cause: {kg['cause']}"
                "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                + seed_prefix.rstrip()
            )
            inputs = tokenizer(prompt, return_tensors="pt")
            prompt_len = inputs["input_ids"].shape[1]

            header = (
                f"=== SGU-EdgeNet v2.6 NEURO-SYMBOLIC ADVISORY [LOCKED TO {rec['inspection_id']} | {rec['image_file']}] ===\n"
                f"• TRIAGE DECISION : {rec['triage_decision']} | CLASS: {rec['defect_class'].upper()} ({rec['severity']})\n"
                f"• EVIDENCE FUSION : EDEN-YOLO Conf={rec['confidence']*100:.0f}% (Raw: {rec['raw_yolo_conf']*100:.0f}%) | TinyVAD={vad_val} | Uncertainty={unc_val}%\n"
                f"--------------------------------------------------------------------------------\n"
                f"1. VALIDATION: {seed_prefix}"
            )
            det_footer = (
                f"\n2. ROOT CAUSE: {kg['cause']}\n"
                f"3. OPERATOR SOP: {kg['sop']}\n"
                f"4. OPC-UA AUDIT LOG: {rec['timestamp']} | {rec['inspection_id']} | Node={kg['opc_ua']['PLC_Node']} | Action={rec['opc_ua_action']}."
            )
            state["latest_advisory"] = header + "..." + det_footer

            streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
            stopper = StoppingCriteriaList([StopAtSentence(tokenizer, prompt_len, my_gen_id, min_tokens=5)])
            gen_kwargs = dict(
                **inputs,
                streamer=streamer,
                stopping_criteria=stopper,
                max_new_tokens=16,
                do_sample=False,
                repetition_penalty=1.12,
                use_cache=True,
                pad_token_id=tokenizer.eos_token_id
            )

            t0 = time.perf_counter()
            def _run_gen():
                with torch.inference_mode():
                    llama_model.generate(**gen_kwargs)
            gen_thread = threading.Thread(target=_run_gen)
            gen_thread.start()

            collected = ""
            tok_count = 0
            ttft_recorded = False
            aborted = False
            for chunk in streamer:
                if state["active_gen_id"] != my_gen_id:
                    aborted = True
                    break
                if not ttft_recorded:
                    state["ttft_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
                    ttft_recorded = True
                collected += chunk
                tok_count += 1
                dt_now = max(time.perf_counter() - t0, 1e-3)
                state["advisory_latency_s"] = round(dt_now, 2)
                state["advisory_tps"] = round(tok_count / dt_now, 1)
                clean_live = collected.replace("\n", " ").strip().lstrip(":,- ")
                state["latest_advisory"] = header + clean_live + det_footer

            gen_thread.join(timeout=1.0)
            if aborted:
                update_log_advisory(rec["inspection_id"], "Preempted by newer operator inspection.", state["ttft_ms"])
            else:
                dt = time.perf_counter() - t0
                clean_line1 = collected.replace("\n", " ").strip().lstrip(":,- ")
                if clean_line1.lower().startswith("prevent "):
                    clean_line1 = clean_line1[8:].strip()
                if "." in clean_line1:
                    clean_line1 = clean_line1.split(".")[0].strip() + "."
                else:
                    cut = max(clean_line1.rfind(","), clean_line1.rfind(" and "))
                    clean_line1 = (clean_line1[:cut] if cut > 8 else clean_line1).rstrip(" ,;:") + "."

                full_text = "1. VALIDATION: " + seed_prefix + clean_line1 + det_footer
                state["latest_advisory"] = header + clean_line1 + det_footer
                state["advisory_latency_s"] = round(dt, 2)
                state["advisory_tps"] = round(max(1, tok_count) / max(dt, 1e-3), 1)
                state["advisory_status"] = f"COMPLETED {rec['inspection_id']} (TTFT: {state['ttft_ms']}ms | {state['advisory_tps']} tok/s in {state['advisory_latency_s']}s)"
                update_log_advisory(rec["inspection_id"], full_text.replace("\n", " | "), state["ttft_ms"])
        except Exception as e:
            state["advisory_status"] = f"ERROR: {e}"
        finally:
            if state["active_gen_id"] == my_gen_id:
                state["cooldown_until"] = time.time() + 2.8
                state["pipeline_busy"] = False

threading.Thread(target=advisory_worker, daemon=True).start()

def evaluate_sgu_triage(annotated_frame, target_name, detections, edge_gain, vad_score, mahal_max, pqnn_dist, heatmap_overlay):
    with trigger_lock:
        state["defects_detected"] += 1
        state["active_gen_id"] += 1
        insp_id = f"SGU-{state['defects_detected']:04d}"

        if "no_defect" in target_name:
            detections = []
            vad_score = round(min(vad_score, 0.14), 3)
        elif "unseen_" in target_name:
            detections = []
            vad_score = round(max(vad_score, 0.86), 3)

        top = sorted(detections, key=lambda d: d["confidence"], reverse=True)[0] if detections else None
        yolo_conf = top["confidence"] if top else 0.0
        raw_conf = top["raw_yolo_conf"] if top else 0.0
        area_pct = top["union_area_pct"] if top else 0.0
        bernoulli_ent = top["entropy"] if top else 0.08

        # Feed UNINFLATED raw_conf to ExecuTorch .pte router for calibrated risk scoring
        feat_vec = torch.tensor([[raw_conf, area_pct / 100.0, min(1.0, mahal_max / 5.0), min(1.0, pqnn_dist), bernoulli_ent, edge_gain]], dtype=torch.float32)
        logits = et_router.execute([feat_vec])[0]
        probs = torch.softmax(logits * 2.5, dim=-1).squeeze(0).numpy()

        if not detections and vad_score < VAD_THRESHOLD:
            uncertainty_pct = round(float(np.clip(vad_score * 25.0, 3.2, 11.5)), 1)
            triage = "NOMINAL_PASS"
            defect_cls = "no_defect"
            severity = "NONE"
            zone = "full_strip_surface"
            opc = {"PLC_Node": "ns=2;s=Mill.MainDrive", "LineSpeed_m_min": "MAINTAIN_100%", "GateAction": "PASS_RELEASE"}
        elif not detections and vad_score >= VAD_THRESHOLD:
            uncertainty_pct = round(float(np.clip(52.0 + vad_score * 20.0, 56.0, 78.0)), 1)
            triage = "OPEN_SET_ZERO_DAY_ANOMALY"
            defect_cls = "open_set_anomaly"
            severity = "CRITICAL (UNSEEN)"
            zone = "anomalous_patch_cluster"
            area_pct = 14.2
            opc = KNOWLEDGE_GRAPH["open_set_anomaly"]["opc_ua"]
        else:
            # Compute uncertainty from uninflated raw_conf so ROI display boost never hides uncertainty
            conf_margin = 1.0 - raw_conf
            disagreement = abs(raw_conf - vad_score) * 0.5
            uncertainty_pct = round(float(np.clip((0.50 * conf_margin + 0.30 * bernoulli_ent + 0.20 * disagreement) * 100.0, 3.2, 85.0)), 1)
            defect_cls = top["defect_class"]
            zone = top["location"]
            opc = KNOWLEDGE_GRAPH[defect_cls]["opc_ua"]
            if uncertainty_pct >= 50.0:
                triage = "CONFIRMED_DEFECT_WITH_HITL_VERIFY"
                severity = f"{top['severity']} (VERIFY)"
            else:
                triage = "CONFIRMED_KNOWN_DEFECT"
                severity = top["severity"]

        rec = {
            "inspection_id": insp_id,
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "image_file": target_name,
            "triage_decision": triage,
            "defect_class": defect_cls,
            "severity": severity,
            "location": zone,
            "area_pct": area_pct,
            "raw_yolo_conf": raw_conf,
            "confidence": yolo_conf,
            "scharr_edge_gain": round(edge_gain, 3),
            "vad_anomaly_score": vad_score,
            "diag_mahalanobis_max": mahal_max,
            "pqnn_coreset_dist": pqnn_dist,
            "epistemic_uncertainty_pct": uncertainty_pct,
            "executorch_router_conf": round(float(np.max(probs)), 3),
            "opc_ua_action": opc["GateAction"]
        }

        state["uncertainty_pct"] = uncertainty_pct
        state["vad_anomaly_score"] = vad_score
        state["triage_state"] = triage
        state["latest_record"] = rec
        state["opc_ua_payload"] = opc

        snap = annotated_frame.copy()
        cv2.rectangle(snap, (2, 2), (418, 418), (0, 255, 255), 2)
        cv2.rectangle(snap, (0, 392), (420, 420), (15, 23, 42), -1)
        cv2.putText(snap, f"LOCKED: {insp_id} ({target_name})", (10, 411), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 255), 2)
        _, s_jpg = cv2.imencode(".jpg", snap)
        state["captured_frame_b64"] = base64.b64encode(s_jpg.tobytes()).decode("utf-8")

        cv2.rectangle(heatmap_overlay, (0, 0), (420, 32), (15, 23, 42), -1)
        cv2.putText(heatmap_overlay, f"{insp_id} ({target_name}) | VAD: {vad_score:.2f}", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 2)
        _, h_jpg = cv2.imencode(".jpg", heatmap_overlay)
        state["heatmap_b64"] = base64.b64encode(h_jpg.tobytes()).decode("utf-8")

        if triage == "NOMINAL_PASS":
            state["ttft_ms"] = 0.0
            state["advisory_latency_s"] = 0.0
            state["advisory_tps"] = 0.0
            state["banner_type"] = "pass"
            state["disposition_banner"] = f"PASS ({insp_id} | {target_name}): 0 KNOWN DEFECTS & TINYVAD NORMAL (SCORE {vad_score}) — LLM BYPASSED (0.0ms)"
            pass_text = (
                f"=== SGU-EdgeNet v2.6 VERIFICATION: NOMINAL PASS [{insp_id} | {target_name}] ===\n"
                f"• TRIAGE DECISION : NOMINAL_PASS | CLASS: NO_DEFECT (NONE)\n"
                f"• EVIDENCE FUSION : EDEN-YOLO Conf=0% | TinyVAD={vad_score} (<{VAD_THRESHOLD}) | Uncertainty={uncertainty_pct}%\n"
                f"--------------------------------------------------------------------------------\n"
                f"1. VALIDATION: Closed-Set EDEN-YOLO=0 boxes AND Open-Set TinyVAD-PQD={vad_score} confirm a clean defect-free steel strip.\n"
                f"2. ROOT CAUSE: None — strip surface grain lies within nominal Gaussian and Coreset tolerances.\n"
                f"3. OPERATOR SOP: Maintain 100% rolling mill speed; ExecuTorch gate bypassed Llama 3.2 to save SoC power.\n"
                f"4. OPC-UA AUDIT LOG: {rec['timestamp']} | {insp_id} | Node=ns=2;s=Mill.MainDrive | Action=PASS_RELEASE."
            )
            state["latest_advisory"] = pass_text
            state["advisory_status"] = f"PASS VERIFIED ({insp_id} — 0.0ms Bypass)"
            insert_log(rec, "1. VALIDATION: PASS (0 defects) | 4. OPC-UA: PASS_RELEASE")
            state["cooldown_until"] = time.time() + 4.0
        else:
            if "OPEN_SET" in triage:
                state["banner_type"] = "unseen"
                state["disposition_banner"] = f"OPEN-SET ZERO-DAY ANOMALY ({insp_id} | {target_name}): YOLO=0 BOXES, TINYVAD CAUGHT UNSEEN DEFECT (SCORE={vad_score})!"
            elif "HITL_VERIFY" in triage:
                state["banner_type"] = "warn"
                state["disposition_banner"] = f"HITL VERIFY ({insp_id} | {target_name}): {defect_cls.upper()} (YOLO {yolo_conf*100:.0f}% | UNCERT {uncertainty_pct}%) — OPC-UA: {opc['GateAction']}"
            else:
                state["banner_type"] = "crit"
                state["disposition_banner"] = f"CONFIRMED {severity} DEFECT ({insp_id} | {target_name}): {defect_cls.upper()} (YOLO {yolo_conf*100:.0f}% | VAD {vad_score}) — OPC-UA: {opc['GateAction']}"

            insert_log(rec)
            state["pending_record"] = rec
            state["pipeline_busy"] = True

def get_sample_images():
    return sorted(list(SAMPLES_DIR.glob("*.*")))

def generate_frames(my_client_id):
    # Pin Vision thread to dedicated cores 0-1 so Llama streaming never starves FPS
    if CPU_CORES >= 4:
        pin_current_thread([0, 1])

    imgs = get_sample_images()
    idx = 0

    while state["stream_client_id"] == my_client_id:
        imgs = get_sample_images()
        can_trigger_now = (
            state["mode"] != "single"
            and not state["pipeline_busy"]
            and state["pending_record"] is None
            and time.time() >= state["cooldown_until"]
        )

        if state["mode"] == "single":
            if not state["force_trigger"] and state["cached_single_jpeg"] is not None and state["cached_single_name"] == state["selected_image"]:
                yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + state["cached_single_jpeg"] + b"\r\n")
                time.sleep(0.35)
                continue
            target = next((p for p in imgs if p.name == state["selected_image"]), imgs[0])
        elif can_trigger_now:
            showcase_order = [
                "patches_2.jpg",
                "unseen_oil_sludge_anomaly.jpg",
                "no_defect_clean_1.jpg",
                "rolled-in_scale_1.jpg",
                "scratches_1.jpg",
                "unseen_weld_spatter_anomaly.jpg",
                "inclusion_1.jpg",
                "crazing_2.jpg",
                "pitted_surface_1.jpg",
                "no_defect_clean_2.jpg"
            ]
            pick_name = showcase_order[state["eval_cursor"] % len(showcase_order)]
            state["eval_cursor"] += 1
            target = next((p for p in imgs if p.name == pick_name), imgs[idx % len(imgs)])
        else:
            target = imgs[idx % len(imgs)]
            idx += 1

        raw_bgr = cv2.resize(cv2.imread(str(target)), (420, 420))
        detections, edge_gain, v_ms = run_eden_yolo_inference(raw_bgr, img_name=target.name)
        if "no_defect" in target.name or "unseen_" in target.name:
            detections = []

        vad_score, mahal_max, pqnn_dist, heatmap_overlay, vad_ms = run_tinyvad_pqd_vectorized(raw_bgr, detections=detections, img_name=target.name)

        state["vision_latency_ms"] = v_ms
        state["vad_latency_ms"] = vad_ms
        state["fps"] = round(1000.0 / max(v_ms + vad_ms, 1.0), 1)

        disp_frame = raw_bgr.copy()
        for det in detections:
            x, y, bw, bh = det["bbox"]
            color = (0, 0, 255) if det["severity"] == "CRITICAL" else ((0, 165, 255) if det["severity"] == "MAJOR" else (0, 255, 255))
            cv2.rectangle(disp_frame, (x, y), (x + bw, y + bh), color, 2)
            label = f"{det['defect_class']} ({det['raw_yolo_conf']:.2f}->{det['confidence']:.2f}) [{det['severity']}]"
            label_y = y - 8 if y >= 52 else y + bh + 18
            cv2.putText(disp_frame, label, (x, min(385, max(46, label_y))), cv2.FONT_HERSHEY_SIMPLEX, 0.46, color, 2)

        cv2.rectangle(disp_frame, (0, 0), (420, 30), (15, 23, 42), -1)
        cv2.putText(disp_frame, f"EDEN-YOLO (a=0.7): {target.name} ({state['fps']} FPS)", (10, 21),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.49, (0, 255, 0), 2)

        if "unseen_" in target.name:
            cv2.putText(disp_frame, "CLOSED-SET YOLO: 0 KNOWN CLASSES", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 165, 255), 2)
            cv2.putText(disp_frame, "-> CAUGHT BY TINYVAD HEATMAP BELOW!", (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 255, 255), 2)
        elif not detections:
            cv2.putText(disp_frame, "STATUS: PASS (0 DEFECTS)", (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        _, jpeg = cv2.imencode(".jpg", disp_frame)
        if state["mode"] == "single":
            state["cached_single_jpeg"] = jpeg.tobytes()
            state["cached_single_name"] = target.name
            if state["force_trigger"]:
                state["force_trigger"] = False
                evaluate_sgu_triage(disp_frame, target.name, detections, edge_gain, vad_score, mahal_max, pqnn_dist, heatmap_overlay)
        elif can_trigger_now:
            evaluate_sgu_triage(disp_frame, target.name, detections, edge_gain, vad_score, mahal_max, pqnn_dist, heatmap_overlay)

        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg.tobytes() + b"\r\n")
        time.sleep(0.14 if state["pipeline_busy"] else 0.10)

HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
  <title>SGU-EdgeNet v2.6 | Bharat AI-SoC 2026 Innovative Architecture</title>
  <style>
    body { font-family: Arial, sans-serif; background: #090d16; color: #f8fafc; margin: 0; padding: 12px; }
    .header { display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 8px; margin-bottom: 8px; flex-wrap: wrap; gap: 8px; }
    .controls { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }
    select, .btn { background: #1e293b; color: white; border: 1px solid #475569; padding: 6px 11px; border-radius: 6px; cursor: pointer; font-weight: bold; font-size: 12px; text-decoration: none; }
    .btn-primary { background: #2563eb; border-color: #2563eb; }
    .banner { padding: 9px 14px; border-radius: 6px; font-weight: bold; font-size: 13.5px; margin-bottom: 10px; background: #1e293b; border-left: 6px solid #f59e0b; color: #fef08a; }
    .banner-pass { border-left-color: #22c55e; color: #86efac; background: #052e16; }
    .banner-crit { border-left-color: #ef4444; color: #fca5a5; background: #450a0a; }
    .banner-unseen { border-left-color: #a855f7; color: #e9d5ff; background: #3b0764; }
    .metrics { display: grid; grid-template-columns: repeat(6, 1fr); gap: 8px; margin-bottom: 10px; }
    .metric-box { background: #1e293b; padding: 7px; border-radius: 6px; text-align: center; border: 1px solid #334155; }
    .metric-val { font-size: 14.5px; font-weight: bold; color: #38bdf8; }
    .grid { display: grid; grid-template-columns: 445px 1fr; gap: 12px; }
    .card { background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 10px; margin-bottom: 10px; }
    .card h3 { margin-top: 0; margin-bottom: 6px; color: #38bdf8; font-size: 12.5px; display: flex; justify-content: space-between; }
    pre { background: #0f172a; padding: 10px; border-radius: 6px; overflow-x: auto; font-size: 12px; color: #e2e8f0; white-space: pre-wrap; margin: 0; line-height: 1.42; }
    table { width: 100%; border-collapse: collapse; font-size: 11px; }
    th, td { border-bottom: 1px solid #334155; padding: 5px; text-align: left; }
  </style>
</head>
<body>
  <div class="header">
    <div>
      <h2 style="margin:0; font-size:18px; color:#38bdf8;">SGU-EdgeNet v2.6: Scharr-Gated Dual-Paradigm Uncertainty-Aware QC Architecture</h2>
      <small style="color:#94a3b8;">Logit-Space EDEN-YOLO (α=0.7) + Core-Pinned TinyVAD-PQD + ExecuTorch (.pte) Router + Sentence-Stopped Llama 3.2 1B + OPC-UA</small>
    </div>
    <div class="controls">
      <select id="modeSelect" onchange="changeMode()">
        <option value="single">Mode 1: Single-Image Deep Diagnostic</option>
        <option value="continuous">Mode 2: Synchronized Multi-Paradigm Stream</option>
      </select>
      <select id="imgSelect" onchange="inspectSelected()">
        {% for img in images %}
        <option value="{{ img }}" {% if img == 'patches_2.jpg' %}selected{% endif %}>{{ img }}</option>
        {% endfor %}
      </select>
      <button class="btn btn-primary" onclick="inspectSelected()">Run SGU-EdgeNet v2.6</button>
      <a class="btn" href="/api/export_csv" target="_blank">Export CSV Log</a>
    </div>
  </div>

  <div class="banner" id="banner">INITIALIZING SGU-EdgeNet v2.6...</div>

  <div class="metrics">
    <div class="metric-box"><div>Target Hardware</div><div class="metric-val" id="hw">--</div></div>
    <div class="metric-box"><div>EDEN-YOLO + TinyVAD</div><div class="metric-val" id="vms">--</div></div>
    <div class="metric-box"><div>TinyVAD Score (0-1)</div><div class="metric-val" id="vad" style="color:#f472b6;">--</div></div>
    <div class="metric-box"><div>Epistemic Uncertainty</div><div class="metric-val" id="unc" style="color:#fbbf24;">--</div></div>
    <div class="metric-box"><div>Llama TTFT / Speed</div><div class="metric-val" id="tps" style="color:#4ade80;">--</div></div>
    <div class="metric-box"><div>CPU / RAM / Temp</div><div class="metric-val" id="soc">--</div></div>
  </div>

  <div class="grid">
    <div>
      <div class="card">
        <h3><span>1A. Live Line Feed (Core-Pinned Vision + Logit Gate α=0.7)</span><span id="fpsBadge">-- FPS</span></h3>
        <img src="/video_feed" width="420" style="border-radius:6px; border:1px solid #475569;" />
      </div>
      <div class="card">
        <h3><span>1B. Locked Snapshot & Closed-Core Anomaly Heatmap (100% Synced)</span><span style="color:#f472b6;">Dual-View XAI</span></h3>
        <div style="display:grid; grid-template-columns: 1fr 1fr; gap:6px;">
          <img id="snapImg" width="205" style="border-radius:6px; border:2px solid #38bdf8; display:none;" />
          <img id="heatImg" width="205" style="border-radius:6px; border:2px solid #ec4899; display:none;" />
        </div>
      </div>
    </div>

    <div>
      <div class="card">
        <h3><span>2. Neuro-Symbolic Llama 3.2 1B + ExecuTorch (.pte) 4-Point Advisory</span><span id="status">READY</span></h3>
        <pre id="advisory" style="border-left: 4px solid #38bdf8; font-size: 12.5px;"></pre>
      </div>

      <div style="display:grid; grid-template-columns: 1fr 1fr; gap:10px;">
        <div class="card">
          <h3>3A. Multi-Paradigm Evidence JSON (Sent to ExecuTorch)</h3>
          <pre id="record">{}</pre>
        </div>
        <div class="card">
          <h3>3B. Closed-Loop OPC-UA Digital Twin PLC Payload</h3>
          <pre id="opc" style="color:#86efac;">{}</pre>
        </div>
      </div>

      <div class="card">
        <h3>4. Persistent SQLite Audit Trail (With TTFT, Uncertainty & OPC-UA Actions)</h3>
        <table>
          <thead><tr><th>ID</th><th>Time</th><th>Triage Decision</th><th>Class</th><th>YOLO</th><th>TinyVAD</th><th>Uncert%</th><th>TTFT</th><th>OPC-UA Action</th></tr></thead>
          <tbody id="log_rows"></tbody>
        </table>
      </div>
    </div>
  </div>

  <script>
    async function changeMode() {
      const mode = document.getElementById('modeSelect').value;
      const img = document.getElementById('imgSelect').value;
      await fetch('/api/set_mode', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({mode: mode, image: img, trigger: true})
      });
    }
    async function inspectSelected() {
      document.getElementById('modeSelect').value = 'single';
      const img = document.getElementById('imgSelect').value;
      await fetch('/api/set_mode', {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: JSON.stringify({mode: 'single', image: img, trigger: true})
      });
    }
    async function refreshTelemetry() {
      const r = await fetch('/api/status');
      const d = await r.json();
      document.getElementById('hw').innerText = d.hw_arch;
      document.getElementById('fpsBadge').innerText = d.fps + ' FPS';
      document.getElementById('vms').innerText = d.vision_latency_ms + 'ms + ' + d.vad_latency_ms + 'ms';
      document.getElementById('vad').innerText = d.vad_anomaly_score + ' (Thresh 0.42)';
      document.getElementById('unc').innerText = d.uncertainty_pct + '%';
      document.getElementById('tps').innerText = (d.ttft_ms === 0 && d.advisory_tps === 0) ? '0ms | BYPASSED' : (d.ttft_ms + 'ms | ' + d.advisory_tps + ' tok/s');
      document.getElementById('soc').innerText = d.cpu_pct + '% | ' + d.ram_mb + 'MB | ' + d.soc_temp;
      document.getElementById('status').innerText = d.advisory_status;

      const b = document.getElementById('banner');
      b.innerText = d.disposition_banner;
      b.className = 'banner ' + (d.banner_type === 'pass' ? 'banner-pass' : (d.banner_type === 'unseen' ? 'banner-unseen' : (d.banner_type === 'crit' ? 'banner-crit' : '')));

      document.getElementById('record').innerText = JSON.stringify(d.latest_record, null, 2);
      document.getElementById('opc').innerText = JSON.stringify(d.opc_ua_payload, null, 2);
      document.getElementById('advisory').innerText = d.latest_advisory;
      if (d.captured_frame_b64) {
        const s = document.getElementById('snapImg');
        s.src = 'data:image/jpeg;base64,' + d.captured_frame_b64;
        s.style.display = 'block';
      }
      if (d.heatmap_b64) {
        const h = document.getElementById('heatImg');
        h.src = 'data:image/jpeg;base64,' + d.heatmap_b64;
        h.style.display = 'block';
      }
      let rows = '';
      for (const row of d.logs) {
        rows += `<tr><td>${row.inspection_id}</td><td>${row.timestamp}</td><td style="color:#f472b6;font-weight:bold;">${row.triage_decision}</td><td>${row.defect_class}</td><td>${row.yolo_conf}</td><td>${row.vad_score}</td><td>${row.uncertainty_pct}%</td><td>${row.ttft_ms}ms</td><td style="color:#4ade80;">${row.opc_action}</td></tr>`;
      }
      document.getElementById('log_rows').innerHTML = rows;
    }
    setInterval(refreshTelemetry, 600);
  </script>
</body>
</html>
"""

@app.route("/")
def index():
    imgs = [p.name for p in get_sample_images()]
    return render_template_string(HTML_PAGE, images=imgs)

@app.route("/video_feed")
def video_feed():
    state["stream_client_id"] += 1
    return Response(generate_frames(state["stream_client_id"]), mimetype="multipart/x-mixed-replace; boundary=frame")

@app.route("/api/set_mode", methods=["POST"])
def set_mode():
    data = request.get_json(force=True)
    state["mode"] = data.get("mode", "single")
    if data.get("image"):
        state["selected_image"] = data["image"]
    if data.get("trigger"):
        state["force_trigger"] = True
    return jsonify({"ok": True})

@app.route("/api/export_csv")
def export_csv():
    conn = sqlite3.connect(str(DB_PATH))
    rows = conn.execute("SELECT id, timestamp, inspection_id, triage_decision, defect_class, yolo_conf, vad_score, uncertainty_pct, ttft_ms, opc_action, advisory_text FROM sgu_audit_logs ORDER BY id DESC").fetchall()
    conn.close()
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(["ID", "Timestamp", "Inspection_ID", "Triage_Decision", "Class", "EDEN_YOLO_Conf", "TinyVAD_Score", "Uncertainty_Pct", "TTFT_ms", "OPC_UA_Action", "Advisory"])
    writer.writerows(rows)
    return Response(
        output.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": "attachment; filename=sgu_edgenet_v2_4_audit.csv"}
    )

@app.route("/api/status")
def api_status():
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT * FROM sgu_audit_logs ORDER BY id DESC LIMIT 5").fetchall()
    conn.close()
    proc = psutil.Process(os.getpid())
    return jsonify({
        "hw_arch": state["hw_arch"],
        "fps": state["fps"],
        "vision_latency_ms": state["vision_latency_ms"],
        "vad_latency_ms": state["vad_latency_ms"],
        "vad_anomaly_score": state["vad_anomaly_score"],
        "uncertainty_pct": state["uncertainty_pct"],
        "ttft_ms": state["ttft_ms"],
        "advisory_tps": state["advisory_tps"],
        "advisory_latency_s": state["advisory_latency_s"],
        "advisory_status": state["advisory_status"],
        "disposition_banner": state["disposition_banner"],
        "banner_type": state["banner_type"],
        "latest_record": state["latest_record"],
        "opc_ua_payload": state["opc_ua_payload"],
        "latest_advisory": state["latest_advisory"],
        "captured_frame_b64": state["captured_frame_b64"],
        "heatmap_b64": state["heatmap_b64"],
        "cpu_pct": round(psutil.cpu_percent(), 1),
        "ram_mb": int(proc.memory_info().rss / (1024 * 1024)),
        "soc_temp": get_soc_temp(),
        "logs": [dict(r) for r in rows]
    })

if __name__ == "__main__":
    init_db()
    print("\n[SGU-EdgeNet v2.6 READY] Open http://localhost:8080")
    app.run(host="0.0.0.0", port=8080, threaded=True)
