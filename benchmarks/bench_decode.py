"""End-to-end decode throughput harness behind the published throughput table (vLLM 0.16, Qwen3-8B-AWQ, one RTX 4090). MIT.

    pip install vllm==0.16.0
    python benchmarks/bench_decode.py --mode native --models /models    # stock vLLM
    python benchmarks/bench_decode.py --mode lora   --models /models \
        --lora-module up_proj --lora-layers 4,8,12,16,20,24,28,32          # vLLM multi-LoRA r8, 1 adapter per request

Modes, each in its own process, same harness, same prompts:
  native : stock vLLM, no adapters
  lora   : stock vLLM multi-LoRA, rank 8 on one MLP projection of 8 layers (your choice of module and layers;
           vLLM's multi-LoRA cost is dominated by per-request adapter gathering, not by which projection), every
           request a distinct adapter
The third row of the published table (every request a distinct .kmap) was measured on the commercial ZeroFlops
serving engine with the same prompts and the same step_ms definition. That engine is proprietary; its raw output is
results/bench_e2e_zeroflops.json, next to our runs of the two modes above. To check the live service yourself, run
benchmarks/verify_live.py against api.zeroflops.com.
step_ms = (t(generate 1+G tokens) - t(generate 1 token)) / G, median of 3 (prefill and scheduling cancel out).
Prefix caching is off for the throughput runs (every prompt is distinct anyway).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT))

BS_LIST = [1, 2, 4, 8, 16, 32, 64]
N_CHECK = 8


HIDDEN, INTER = 4096, 12288          # Qwen3-8B
SHAPES = {"down_proj": (INTER, HIDDEN), "q_proj": (HIDDEN, HIDDEN), "o_proj": (HIDDEN, HIDDEN)}


def make_loras(d: Path, n: int, module: str, layers, rank=8):
    """n random rank-8 LoRAs on `module` of the given layers (throughput only; weights are noise).
    MLP input projections map hidden -> intermediate; see SHAPES for the others."""
    k_in, k_out = SHAPES.get(module, (HIDDEN, INTER))
    import torch
    from safetensors.torch import save_file
    paths = []
    for i in range(n):
        p = d / f"lora{i}"
        if not (p / "adapter_model.safetensors").exists():
            p.mkdir(parents=True, exist_ok=True)
            g = torch.Generator().manual_seed(i)
            t = {}
            part = "self_attn" if module in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
            for l in layers:
                pre = f"base_model.model.model.layers.{l}.{part}.{module}"
                t[pre + ".lora_A.weight"] = (torch.randn(rank, k_in, generator=g) * 0.01).half()
                t[pre + ".lora_B.weight"] = (torch.randn(k_out, rank, generator=g) * 0.01).half()
            save_file(t, str(p / "adapter_model.safetensors"))
            (p / "adapter_config.json").write_text(json.dumps({
                "peft_type": "LORA", "r": rank, "lora_alpha": 2 * rank, "target_modules": [module],
                "layers_to_transform": list(layers), "bias": "none", "task_type": "CAUSAL_LM",
                "base_model_name_or_path": "Qwen/Qwen3-8B"}))
        paths.append(str(p))
    return paths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="/models")
    ap.add_argument("--out", default="results/rerun")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--mode", required=True, choices=["native", "lora"])
    ap.add_argument("--lora-module", default="up_proj", help="projection the LoRAs adapt (lora mode)")
    ap.add_argument("--lora-layers", default="4,8,12,16,20,24,28,32", help="comma-separated layer indices (lora mode)")
    a = ap.parse_args()
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    import torch
    from vllm import SamplingParams
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fn = out / f"bench_e2e_{a.mode}.json"
    res = {"mode": a.mode, "model": "Qwen3-8B-AWQ", "gen_tokens": a.gen, "bs": {}, "gpu": torch.cuda.get_device_name()}
    import vllm
    res["vllm"] = vllm.__version__
    prompt_ids = [[(i * 7919 + j * 104729) % 30000 + 1000 for j in range(32)] for i in range(max(BS_LIST))]
    sp1 = SamplingParams(max_tokens=1, temperature=0, ignore_eos=True)
    spn = SamplingParams(max_tokens=a.gen + 1, temperature=0, ignore_eos=True)
    spc = SamplingParams(max_tokens=64, temperature=0, ignore_eos=True)

    def step_time(gen, bs):
        gen(bs, spn)  # warm
        t1s, tns = [], []
        for _ in range(3):
            t = time.perf_counter()
            gen(bs, sp1)
            t1s.append(time.perf_counter() - t)
            t = time.perf_counter()
            gen(bs, spn)
            tns.append(time.perf_counter() - t)
        t1, tn = sorted(t1s)[1], sorted(tns)[1]
        step = (tn - t1) / a.gen
        return {"step_ms": step * 1e3, "decode_tok_s": bs / step, "t1_s": t1, "tn_s": tn}

    common = dict(model=os.path.join(a.models, "Qwen3-8B-AWQ"), quantization="awq_marlin", dtype="float16",
                  max_model_len=512, gpu_memory_utilization=0.88, enable_prefix_caching=False,
                  max_num_seqs=128, tokenizer=os.path.join(a.models, "Qwen3-8B"))
    t0 = time.time()
    if a.mode == "native":
        from vllm import LLM
        llm = LLM(**common)
        res["startup_s"] = time.time() - t0
        gen = lambda bs, sp: llm.generate([{"prompt_token_ids": p} for p in prompt_ids[:bs]], sp, use_tqdm=False)
        for bs in BS_LIST:
            res["bs"][bs] = step_time(gen, bs)
            print("native", bs, res["bs"][bs], flush=True)
        res["check_tokens"] = [list(o.outputs[0].token_ids) for o in
                               llm.generate([{"prompt_token_ids": p} for p in prompt_ids[:N_CHECK]], spc, use_tqdm=False)]
    elif a.mode == "lora":
        from vllm import LLM
        from vllm.lora.request import LoRARequest
        n_l = max(BS_LIST)
        layers = [int(x) for x in a.lora_layers.split(",")]
        paths = make_loras(Path(a.out) / "loras", n_l, a.lora_module, layers)
        res["lora"] = {"module": a.lora_module, "layers": layers, "rank": 8}
        llm = LLM(**common, enable_lora=True, max_loras=n_l, max_lora_rank=8, max_cpu_loras=n_l)
        res["startup_s"] = time.time() - t0
        reqs = [LoRARequest(f"t{i}", i + 1, p) for i, p in enumerate(paths)]
        gen = lambda bs, sp: llm.generate([{"prompt_token_ids": p} for p in prompt_ids[:bs]], sp, use_tqdm=False,
                                          lora_request=reqs[:bs])
        for bs in BS_LIST:
            res["bs"][bs] = step_time(gen, bs)
            print("lora", bs, res["bs"][bs], flush=True)
        res["max_loras"] = n_l
    res["wall_s"] = time.time() - t0
    fn.write_text(json.dumps(res, indent=1))
    print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()
