#!/usr/bin/env bash
D=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/fw2026; LOG=$D/logs/chain4.log
SO=$D/overlay/kernels/vllm_xpu_kernels/_moe_C.abi3.so
JOBS=( "ultrapatched|debug-scaling|jobs_ultrapatched.pbs|$SO" "gptoss_kpatch|debug|jobs_gptoss_kpatch.pbs|$SO" "lagunafp8graph|debug-scaling|jobs_lagunafp8graph.pbs|" )
slot_free(){ local q=$1; local n=$(qstat -u "$USER" 2>/dev/null | awk -v q="$q" '$3 ~ q{print $10}' | grep -c Q); [ "$n" -eq 0 ]; }
echo "$(date -Is) chain4 start" >> $LOG; declare -A d
while :; do left=0
  for j in "${JOBS[@]}"; do IFS='|' read -r n q p pre <<<"$j"; [ -n "${d[$n]}" ] && continue; left=1
    [ -n "$pre" ] && [ ! -f "$pre" ] && continue
    qp=$(echo $q|cut -c1-7)
    if slot_free "$qp"; then out=$(qsub -q $q -o $D/logs/jobs_$n.out $D/$p 2>&1)
      if [[ "$out" == *aurora-pbs* ]]; then echo "$(date -Is) sub $n -> $q $out">>$LOG; d[$n]=1; sleep 20; else echo "$(date -Is) $n fail $out">>$LOG; fi; fi
  done; [ $left -eq 0 ] && break; sleep 45
done; echo "$(date -Is) chain4 done">>$LOG
