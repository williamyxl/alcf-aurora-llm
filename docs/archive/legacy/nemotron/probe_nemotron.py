#!/usr/bin/env python
# Feasibility probe for NVIDIA Nemotron-3-Ultra-550B-A55B (nemotron_h hybrid Mamba2+MoE, INT4 w4a16)
# on Aurora PVC via the frameworks vLLM 0.15.
#
# Goals (fast, single short generation):
#   1) Confirm NemotronHForCausalLM registers & the INT4 (compressed-tensors) checkpoint loads.
#   2) Confirm Mamba2 Triton kernels (causal_conv1d / ssd_* / selective_state_update) run on XPU.
#   3) Confirm one greedy generation produces coherent text (quality gate).
# Emits PROBE_JSON=... with load time, decode tok/s, quality, and any failure stage.

from __future__ import annotations
import argparse, json, os, time, traceback

STAGE = "init"

def main():
    global STAGE
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=1)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--kv-cache-memory-gib", type=float, default=None)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--tag", default="probe")
    args = ap.parse_args()

    result = dict(tag=args.tag, model=args.model, tp=args.tp,
                  max_model_len=args.max_model_len, ok=False, stage=None, err=None)
    try:
        STAGE = "import_vllm"
        import vllm
        from vllm import LLM, SamplingParams
        result["vllm_version"] = vllm.__version__

        STAGE = "check_registry"
        from vllm.model_executor.models.registry import ModelRegistry
        archs = ModelRegistry.get_supported_archs()
        result["nemotron_h_registered"] = "NemotronHForCausalLM" in archs

        STAGE = "install_shim"
        import nemotron_h_shim  # registers nemotron_h -> NemotronHUltraConfig  # noqa: F401

        STAGE = "read_config"
        from transformers import AutoConfig, AutoTokenizer
        cfg = AutoConfig.from_pretrained(args.model, trust_remote_code=True)
        result["model_type"] = getattr(cfg, "model_type", None)
        result["n_layers"] = getattr(cfg, "num_hidden_layers", None)
        qc = getattr(cfg, "quantization_config", None)
        result["quant_method"] = (qc.get("quant_method") if isinstance(qc, dict) else None)

        STAGE = "build_prompt"
        tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        msg = [{"role": "user", "content":
                "In two sentences, what is a metal-organic framework?"}]
        try:
            prompt = tok.apply_chat_template(msg, tokenize=False, add_generation_prompt=True) \
                if getattr(tok, "chat_template", None) else msg[0]["content"]
        except Exception:
            prompt = msg[0]["content"]
        n_prompt = len(tok.encode(prompt))
        result["n_prompt"] = n_prompt

        STAGE = "construct_llm"
        kw = dict(model=args.model, tensor_parallel_size=args.tp, trust_remote_code=True,
                  max_model_len=args.max_model_len, max_num_seqs=args.max_num_seqs,
                  enforce_eager=True, gpu_memory_utilization=args.gpu_mem_util,
                  disable_log_stats=False)
        if args.kv_cache_memory_gib is not None:
            kw["kv_cache_memory_bytes"] = int(args.kv_cache_memory_gib * (1 << 30))
        t0 = time.perf_counter()
        llm = LLM(**kw)
        result["load_s"] = round(time.perf_counter() - t0, 1)

        STAGE = "generate"
        sp1 = SamplingParams(temperature=0.0, max_tokens=1, ignore_eos=True)
        spN = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, ignore_eos=True)
        ta = time.perf_counter(); o1 = llm.generate([prompt], sp1)[0]; w1 = time.perf_counter() - ta
        tb = time.perf_counter(); oN = llm.generate([prompt], spN)[0]; wN = time.perf_counter() - tb
        out = oN.outputs[0]
        nN = len(out.token_ids)
        result["ttft_s"] = round(w1, 4)
        result["prefill_tok_s"] = round(n_prompt / w1, 1) if w1 > 0 else None
        result["decode_tok_s"] = round((nN - 1) / (wN - w1), 2) if (wN > w1 and nN > 1) else None
        text = (out.text or "").strip()
        result["text_preview"] = text[:200]
        result["quality_ok"] = bool(text) and set(text) - {"!", " ", "\n", "\t"} != set() \
            and not all(t == 0 for t in out.token_ids)

        STAGE = "done"
        result["ok"] = bool(result["quality_ok"])
    except Exception as e:
        result["stage"] = STAGE
        result["err"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()[-1500:]
    result.setdefault("stage", STAGE)
    print("PROBE_JSON=" + json.dumps(result, separators=(",", ":")), flush=True)
    print("=== probe done stage=%s ok=%s ===" % (result.get("stage"), result.get("ok")), flush=True)


if __name__ == "__main__":
    main()
