#!/usr/bin/env python
# Support probe: load a Nemotron checkpoint on vLLM XPU and do one short generation.
import argparse, os, time, json, traceback
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--model",required=True); ap.add_argument("--tp",type=int,default=8)
    ap.add_argument("--max-model-len",type=int,default=4096); ap.add_argument("--max-tokens",type=int,default=64)
    ap.add_argument("--gpu-mem-util",type=float,default=0.90); ap.add_argument("--kv-cache-memory-gib",type=float,default=None)
    ap.add_argument("--tag",default="probe"); a=ap.parse_args()
    r=dict(tag=a.tag,model=a.model,tp=a.tp,ok=False,stage="init")
    try:
        from transformers import AutoTokenizer
        from vllm import LLM, SamplingParams
        import vllm; r["vllm"]=vllm.__version__
        r["stage"]="tokenizer"; tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=True)
        msg=[{"role":"user","content":"In two sentences, what is a metal-organic framework?"}]
        try: prompt=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True)
        except Exception: prompt=msg[0]["content"]
        npt=len(tok.encode(prompt))
        kw=dict(model=a.model,tensor_parallel_size=a.tp,trust_remote_code=True,max_model_len=a.max_model_len,
                max_num_seqs=1,enforce_eager=True,gpu_memory_utilization=a.gpu_mem_util,dtype="bfloat16")
        if a.kv_cache_memory_gib: kw["kv_cache_memory_bytes"]=int(a.kv_cache_memory_gib*(1<<30))
        r["stage"]="construct"; t0=time.perf_counter(); llm=LLM(**kw); r["load_s"]=round(time.perf_counter()-t0,1)
        r["stage"]="generate"
        sp1=SamplingParams(temperature=0.0,max_tokens=1,ignore_eos=True)
        spN=SamplingParams(temperature=0.0,max_tokens=a.max_tokens,ignore_eos=True)
        ta=time.perf_counter(); llm.generate([prompt],sp1); w1=time.perf_counter()-ta
        tb=time.perf_counter(); o=llm.generate([prompt],spN)[0]; wN=time.perf_counter()-tb
        n=len(o.outputs[0].token_ids)
        r["ttft_s"]=round(w1,3); r["prefill_tok_s"]=round(npt/w1,1)
        r["decode_tok_s"]=round((n-1)/(wN-w1),2) if wN>w1 and n>1 else None
        r["text"]=o.outputs[0].text[:200]; r["quality_ok"]=len(set(o.outputs[0].text.split()))>8
        r["ok"]=True; r["stage"]="done"
    except BaseException as e:
        r["err"]=f"{type(e).__name__}: {str(e)[:400]}"; r["trace_tail"]="|".join(traceback.format_exc().splitlines()[-4:])[:500]
    print("PROBE_JSON="+json.dumps(r),flush=True)
if __name__=="__main__": main()
