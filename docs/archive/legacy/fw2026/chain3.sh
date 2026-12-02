#!/usr/bin/env bash
# Submit queued work to whichever of debug / debug-scaling has a free slot (1 running+1 queued limit per user, per queue).
D=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/fw2026; LOG=$D/logs/chain3.log
# name|queue|pbs|precondition(file that must exist)
JOBS=(
 "buildmoe|debug|jobs_buildmoe.pbs|"
 "archtest|debug|jobs_archtest.pbs|"
 "ultrapatched|debug-scaling|jobs_ultrapatched.pbs|$D/overlay/kernels/vllm_xpu_kernels/_moe_C.abi3.so"
)
slot_free(){ local q=$1; local n=$(qstat -u "$USER" 2>/dev/null | awk -v q="$q" '$3 ~ "^"substr(q,1,7)' | awk '{print $10}' | grep -c "^Q$"); [ "$n" -eq 0 ]; }
echo "$(date -Is) chain3 start" >> $LOG
declare -A done_
while :; do
  left=0
  for j in "${JOBS[@]}"; do
    IFS='|' read -r name q pbs pre <<<"$j"
    [ -n "${done_[$name]}" ] && continue
    left=1
    [ -n "$pre" ] && [ ! -f "$pre" ] && continue
    if slot_free $q; then
      out=$(qsub -q $q -o $D/logs/jobs_$name.out $D/$pbs 2>&1)
      if [[ "$out" == *aurora-pbs* ]]; then echo "$(date -Is) submitted $name -> $q $out" >> $LOG; done_[$name]=1; sleep 20
      else echo "$(date -Is) $name qsub fail: $out" >> $LOG; fi
    fi
  done
  [ $left -eq 0 ] && break; sleep 45
done
echo "$(date -Is) chain3 done" >> $LOG
