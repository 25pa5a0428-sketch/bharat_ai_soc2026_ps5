import os
os.environ["OMP_NUM_THREADS"] = "4"
os.environ["MKL_NUM_THREADS"] = "4"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import gc
import time
import psutil
import torch
import torchao
import torchao.quantization as tq
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.set_num_threads(4)
BASE_DIR = Path(__file__).resolve().parent.parent
LLAMA_CACHE = Path(os.environ.get("LLAMA_CACHE_DIR", str(BASE_DIR / "models" / "Llama-3.2-1B-Instruct")))

print(f"PyTorch: {torch.__version__} | TorchAO: {getattr(torchao, '__version__', 'unknown')}")

tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct", cache_dir=str(LLAMA_CACHE))

seed_prefix = (
    "Scharr-gated YOLO (86%->89%), corroborated by TinyVAD (0.608), "
    "with moderate 29.7% uncertainty confirms patches (17.7% area), routing the coil for re-pickling to prevent "
)
messages = [
    {
        "role": "system",
        "content": "Steel mill QC engineer. Complete the sentence after 'to prevent' in 5-9 lowercase words naming the downstream damage prevented, ending with a period."
    },
    {
        "role": "user",
        "content": "Defect: patches. Cause: Uneven HCl pickling bath concentration or localized rolling oil stain on strip surface."
    }
]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + seed_prefix.rstrip()
inputs = tokenizer(prompt, return_tensors="pt")
prompt_len = inputs["input_ids"].shape[1]
print(f"Compact v2.5 Prompt Tokens: {prompt_len}\n")

def get_ram_mb():
    return int(psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024))

def build_candidates():
    cands = [("FP32_Baseline", None)]

    # 1. 8da4w (ExecuTorch / KleidiAI primary scheme)
    if hasattr(tq, "Int8DynamicActivationInt4WeightConfig"):
        try:
            cands.append(("TorchAO_8da4w_g32", tq.Int8DynamicActivationInt4WeightConfig(group_size=32)))
        except Exception as e:
            print(f"[SKIP] Int8DynamicActivationInt4WeightConfig: {e}")
    elif hasattr(tq, "int8_dynamic_activation_int4_weight"):
        cands.append(("TorchAO_8da4w_g32", tq.int8_dynamic_activation_int4_weight(group_size=32)))

    # 2. 8da8w (INT8 dynamic activation + INT8 weight)
    if hasattr(tq, "Int8DynamicActivationInt8WeightConfig"):
        try:
            cands.append(("TorchAO_8da8w", tq.Int8DynamicActivationInt8WeightConfig()))
        except Exception as e:
            print(f"[SKIP] Int8DynamicActivationInt8WeightConfig: {e}")
    elif hasattr(tq, "int8_dynamic_activation_int8_weight"):
        cands.append(("TorchAO_8da8w", tq.int8_dynamic_activation_int8_weight()))

    # 3. INT8 Weight-Only
    if hasattr(tq, "Int8WeightOnlyConfig"):
        try:
            cands.append(("TorchAO_Int8WO", tq.Int8WeightOnlyConfig()))
        except Exception as e:
            print(f"[SKIP] Int8WeightOnlyConfig: {e}")
    elif hasattr(tq, "int8_weight_only"):
        cands.append(("TorchAO_Int8WO", tq.int8_weight_only()))

    return cands

def run_bench(name, cfg):
    gc.collect()
    t_load = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.2-1B-Instruct",
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        cache_dir=str(LLAMA_CACHE),
    ).eval()

    if cfg is not None:
        # Protect weight-tied lm_head / embed_tokens from in-place quantization
        tq.quantize_(
            model,
            cfg,
            filter_fn=lambda m, fqn: isinstance(m, torch.nn.Linear) and "lm_head" not in fqn,
        )
        gc.collect()

    ram_mb = get_ram_mb()

    # Warmup 1 token to trigger lazy kernel packing
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=1, do_sample=False, pad_token_id=tokenizer.eos_token_id)

    # Measure TTFT (1 token)
    t0 = time.perf_counter()
    with torch.inference_mode():
        _ = model.generate(**inputs, max_new_tokens=1, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    ttft_ms = (time.perf_counter() - t0) * 1000.0

    # Measure full 14-token decode
    t1 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=14,
            do_sample=False,
            repetition_penalty=1.12,
            use_cache=True,
            pad_token_id=tokenizer.eos_token_id,
        )
    total_s = time.perf_counter() - t1
    gen_toks = int(out.shape[1] - prompt_len)
    decode_s = max(total_s - (ttft_ms / 1000.0), 1e-3)
    decode_tps = max(1, gen_toks - 1) / decode_s
    overall_tps = gen_toks / max(total_s, 1e-3)
    text = tokenizer.decode(out[0][prompt_len:], skip_special_tokens=True).replace("\n", " ").strip()

    print(f"[{name}]")
    print(f"  RAM: {ram_mb} MB | TTFT: {ttft_ms:.1f} ms | Total: {total_s:.2f}s ({gen_toks} tok)")
    print(f"  Decode Speed: {decode_tps:.1f} tok/s (Overall: {overall_tps:.1f} tok/s)")
    print(f"  Output: '...to prevent {text}'\n")

    del model
    gc.collect()

for name, cfg in build_candidates():
    try:
        run_bench(name, cfg)
    except Exception as e:
        print(f"[{name}] FAILED on this CPU/TorchAO build: {e}\n")
