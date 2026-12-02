#!/usr/bin/env bash
# Submit quant-ckpt jobs to debug-scaling, each only after its download completes and the queue is free.
D=/lus/flare/projects/MatSciAI/xiaoliyan/workdir/alcf-aurora-llm/fw2026; LOG=$D/logs/chain2.log
free_queue(){ local n; while :; do n=$(qstat -u "$USER" 2>/dev/null | awk '$3 ~ /debug-s/' | wc -l); [ "$n" -eq 0 ] && break; sleep 60; done; }
wait_dir(){ # $1 model dir, $2 min shard count
  while :; do
    local cfg=$D/models/$1/config.json; local n=$(ls $D/models/$1/*.safetensors 2>/dev/null|wc -l); local inc=$(find $D/models/$1 -name '*.incomplete' 2>/dev/null|wc -l)
    [ -f "$cfg" ] && [ "$n" -ge "$2" ] && [ "$inc" -eq 0 ] && break; sleep 120
  done
}
submit(){ local name=$1 pbs=$2; free_queue; while :; do out=$(qsub -q debug-scaling -o $D/logs/$name.pbs.out $D/$pbs 2>&1); [[ "$out" == *aurora-pbs* ]] && { echo "$(date -Is) submitted $name $out">>$LOG; break; }; echo "$(date -Is) $name retry: $out">>$LOG; sleep 120; done; sleep 30; free_queue; }
echo "$(date -Is) chain2 start">>$LOG
wait_dir poolside-Laguna-S-2.1-FP8 20;  submit laguna_fp8      laguna_fp8.pbs
wait_dir Nemotron-3-Ultra-550B-w4a16 40; submit ultra_int4_vllm ultra_int4_vllm.pbs
wait_dir Nemotron-4-340B-FP8-Dynamic 40; submit n4_fp8_vllm     n4_fp8_vllm.pbs
echo "$(date -Is) chain2 done">>$LOG
