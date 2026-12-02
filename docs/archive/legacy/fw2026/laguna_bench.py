#!/usr/bin/env python
# Single model load: single-stream (TTFT/prefill/decode, chat + quality) then N-way concurrency.
import argparse, json, os, time
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tp", type=int, default=8)
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--max-num-seqs", type=int, default=128)
    ap.add_argument("--num-prompts", type=int, default=512)
    ap.add_argument("--max-tokens", type=int, default=128)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--kv-cache-memory-gib", type=float, default=None)
    ap.add_argument("--long-ctx", type=int, default=0)
    ap.add_argument("--tag", default="laguna")
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(a.model, trust_remote_code=True)
    Q = "What is a metal-organic framework (MOF)? Answer in one short paragraph of clear English."
    def chat(q):
        m = [{"role": "user", "content": q}]
        try:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except Exception:
            return tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    prompt = chat(Q)
    n_prompt = len(tok.encode(prompt))
    print(f"model={a.model} tp={a.tp} mml={a.max_model_len} mns={a.max_num_seqs} n_prompt={n_prompt}", flush=True)

    kw = dict(model=a.model, tensor_parallel_size=a.tp, dtype="bfloat16", trust_remote_code=True,
              max_model_len=a.max_model_len, enforce_eager=True, gpu_memory_utilization=a.gpu_mem_util,
              max_num_seqs=a.max_num_seqs, disable_log_stats=False)
    if a.kv_cache_memory_gib:
        kw["kv_cache_memory_bytes"] = int(a.kv_cache_memory_gib * (1 << 30))
    t0 = time.perf_counter(); llm = LLM(**kw); load_s = time.perf_counter() - t0
    print(f"LLM_constructed load_s={load_s:.1f}", flush=True)

    def gen(p, n, ignore_eos=False):
        sp = SamplingParams(temperature=0.0, max_tokens=n, ignore_eos=ignore_eos)
        t = time.perf_counter(); o = llm.generate([p], sp)[0]; w = time.perf_counter() - t
        return w, o.outputs[0]

    # quality: natural stop, real chat answer
    _, qo = gen(prompt, 200)
    text = qo.text
    print("QUALITY_TEXT=" + json.dumps(text[:400]), flush=True)
    q_ok = bool(text.strip()) and len(set(text.split())) > 15

    # single-stream (two-call method, ignore_eos so length is fixed)
    res = []
    for lab in ("cold", "warm", "warm2"):
        w1, _ = gen(prompt, 1, True)
        wN, oN = gen(prompt, a.max_tokens, True)
        n = len(oN.token_ids)
        d = dict(label=lab, ttft_s=w1, prefill_tok_s=n_prompt / w1, decode_tok_s=(n - 1) / (wN - w1), n_out=n)
        res.append(d); print("SINGLE", json.dumps(d), flush=True)
    single = dict(tag=a.tag, tp=a.tp, load_s=round(load_s, 1), quality_ok=q_ok, warm2=res[-1], cold=res[0], warm=res[1])
    print("SINGLE_JSON=" + json.dumps(single), flush=True)

    # concurrency
    BASE = "What is a metal-organic framework (MOF)? Answer in one clear paragraph. Variation {i}: also mention one application."
    prompts = [chat(BASE.format(i=i)) for i in range(a.num_prompts)]
    npt = sum(len(tok.encode(p)) for p in prompts)
    sp = SamplingParams(temperature=0.0, max_tokens=a.max_tokens, ignore_eos=True)
    llm.generate(prompts[:8], sp)
    t = time.perf_counter(); outs = llm.generate(prompts, sp); wall = time.perf_counter() - t
    n_out = sum(len(o.outputs[0].token_ids) for o in outs)
    ok = sum(1 for o in outs if len(set(o.outputs[0].text.split())) > 5)
    conc = dict(tag=a.tag, tp=a.tp, max_num_seqs=a.max_num_seqs, num_prompts=a.num_prompts, wall_s=round(wall, 2),
                agg_output_tok_s=round(n_out / wall, 1), agg_total_tok_s=round((npt + n_out) / wall, 1),
                req_per_s=round(a.num_prompts / wall, 3), quality_ok_frac=round(ok / len(outs), 3))
    print("CONC_JSON=" + json.dumps(conc), flush=True)

    # optional long-context spot check
    if a.long_ctx:
        filler = "The quick brown fox jumps over the lazy dog. " * (a.long_ctx // 10)
        lp = chat("Summarize the following text in one sentence.\n\n" + filler)
        nl = len(tok.encode(lp))
        w, o = gen(lp, 32)
        print("LONG_JSON=" + json.dumps(dict(n_prompt=nl, wall_s=round(w, 2), prefill_tok_s=round(nl / w, 1),
              text=o.text[:200])), flush=True)
    print("=== done ===", flush=True)


if __name__ == "__main__":
    main()
