#!/usr/bin/env bash
# Sequentially submit jobs to debug-scaling (1 running + 1 queued per-user limit).
# Submits job N+1 once job N has left the Q state. Retries if qsub is rejected (limit shared with other sessions).
R=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm
D=$R/fw2026
LOG=$D/logs/chain.log
Q="-q debug-scaling"
JOBS=(
 "gptoss_llama|-o $D/logs/gptoss_llama_f4hbm.pbs.out -v CTX=4096 $R/gpt-oss-120b/build-vllm-xpu/opus4.8-new_campaign/llama_f4hbm_ctx.pbs"
 "inkling_all|-o $D/logs/inkling_all.pbs.out $D/inkling_all.pbs"
 "ultra_single|-v QUANT=UD-IQ2_M,CTX=8192,NPAR=32,MAXTOK=128 $R/nemotron/serve-llamacpp/bench_debug.pbs"
 "ultra_dp3|-v NREP=3,TPE=4,MODE=fullxpu,QUANT=UD-IQ2_M,CTX=4096,NPAR=8,MAXTOK=128 $R/nemotron/serve-llamacpp/dp3_bench_debug.pbs"
 "n4_single|-v QUANT=i1-Q4_K_M,NTILES=6,CTX=4096,NPAR=1,MAXTOK=128 $R/nemotron/serve-llamacpp-n4/single_bench_debug.pbs"
 "n4_dp|-v NREP=2,TPE=6,QUANT=i1-Q4_K_M,CTX=4096,NPAR=8,MAXTOK=128 $R/nemotron/serve-llamacpp-n4/dp_bench_debug.pbs"
)
echo "$(date -Is) chain start" >> $LOG
prev="9089776.aurora-pbs-0001.hostmgmt.cm.aurora.alcf.anl.gov"
for j in "${JOBS[@]}"; do
  name=${j%%|*}; args=${j#*|}
  # wait until previous job is no longer queued
  while [ -n "$prev" ]; do
    st=$(qstat -x "$prev" 2>/dev/null | awk 'NR>2{print $5}')
    [ "$st" = "Q" ] || [ "$st" = "H" ] || break
    sleep 60
  done
  while true; do
    out=$(qsub $Q $args 2>&1)
    if [[ "$out" == *aurora-pbs* ]]; then prev=${out%%.*}.${out#*.}; echo "$(date -Is) submitted $name -> $out" >> $LOG; break; fi
    echo "$(date -Is) $name qsub retry: $out" >> $LOG; sleep 120
  done
done
echo "$(date -Is) chain done (all submitted)" >> $LOG
