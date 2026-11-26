#!/usr/bin/env bash
# Retry one qsub (any queue in $QUEUES) until the per-user queued-job limit lets it in. Submits only what you pass; never touches other jobs.
#   QUEUES="capacity debug-scaling debug" common/vllm/submit_when_free.sh -N name -v REPO=...,KEY=... common/vllm/jobs/perf_sweep.pbs
# (first walltime in -l is applied per queue: 00:59:00 for debug queues, WALL for capacity)
QUEUES=${QUEUES:-"capacity debug-scaling debug"}; WALL=${WALL:-01:20:00}
while true; do
  for q in $QUEUES; do
    w=00:59:00; [ "$q" = capacity ] && w=$WALL
    if out=$(qsub -q "$q" -l "walltime=$w" "$@" 2>&1); then echo "$(date -Is) submitted to $q: $out"; exit 0; fi
  done
  sleep 180
done
