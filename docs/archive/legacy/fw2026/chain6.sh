#!/usr/bin/env bash
D=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/fw2026; LOG=$D/logs/chain6.log
JOBS=( "beam_arch2|debug|jobs_beamarch.pbs" "muse_arch2|debug|jobs_musearch.pbs" "n4_eager|debug-scaling|jobs_n4eager.pbs" "gptoss_kpatch|debug|jobs_gptoss_kpatch.pbs" )
slot_free(){ local n=$(qstat -u "$USER" 2>/dev/null | awk -v q="$1" '$3 ~ q{print $10}' | grep -c Q); [ "$n" -eq 0 ]; }
echo "$(date -Is) chain6 start">>$LOG; declare -A d
while :; do left=0
  for j in "${JOBS[@]}"; do IFS='|' read -r n q p <<<"$j"; [ -n "${d[$n]}" ] && continue; left=1
    if slot_free "$(echo $q|cut -c1-7)"; then out=$(qsub -q $q -o $D/logs/jobs_$n.out $D/$p 2>&1)
      [[ "$out" == *aurora-pbs* ]] && { echo "$(date -Is) sub $n $out">>$LOG; d[$n]=1; sleep 20; } || true; fi
  done; [ $left -eq 0 ] && break; sleep 40
done; echo "$(date -Is) chain6 done">>$LOG
