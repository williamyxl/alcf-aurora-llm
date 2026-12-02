#!/usr/bin/env bash
# Dry-run tests of common/vllm/serve_api.sh: which engine and load-balancer commands each configuration would start. Nothing is launched.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
REPO=$PWD; fail=0
FAKE=$(mktemp -d); echo "{}" > "$FAKE/config.json"; trap 'rm -rf "$FAKE"' EXIT
chk() { if [ "$2" = "$3" ]; then echo "PASS $1"; else echo "FAIL $1: got [$2] want [$3]"; fail=1; fi; }
run() { # env assignments as args; uses a stub that makes engines_start/wait/stop dry
  env "$@" REPO=$REPO SERVE_DRY=1 LOGS=$FAKE/logs bash -c '
    mkdir -p $LOGS
    source common/env.sh >/dev/null 2>&1
    vllm_env() { VLLM_BIN=/fake/vllm; FWPY=python3; FW=test; }; vllm_overlays() { :; }; vllm_cache() { :; }
    require_file() { :; }; write_endpoint() { echo "ENDPOINT $2"; }
    cp common/vllm/serve_api.sh $LOGS/sa_run.sh
    # make the launcher dry and skip waiting / the load balancer
    ENGINES_DRY=1 STAGGER=0 bash -c "
      source common/env.sh >/dev/null 2>&1; source common/vllm/engines.sh
      engines_wait() { ENG_READY_S=0; return 0; }; engines_stop() { :; }
      wait() { :; }
      $(declare -f vllm_env vllm_overlays vllm_cache require_file write_endpoint)
      source $LOGS/sa_run.sh
    " 2>&1' 2>&1
}
echo "== defaults with KEY: tuned path, rr, 6 x TP2"
out=$(run KEY=laguna-xs-2.1)
chk "6 engines" "$(grep -c '^DRY' <<<"$out")" 6
chk "no enforce-eager" "$(grep -c -- '--enforce-eager' <<<"$out")" 0
chk "16k batch default" "$(grep -c -- '--max-num-batched-tokens 16384' <<<"$out")" 6
chk "reasoning parser from key" "$(grep -c -- '--reasoning-parser poolside_v1' <<<"$out")" 6
chk "policy rr" "$(grep -c 'policy=rr' <<<"$out")" 1
echo "== EAGER=1 BATCHED= restores the old path"
out=$(run KEY=laguna-xs-2.1 EAGER=1 BATCHED=)
chk "enforce-eager on all" "$(grep -c -- '--enforce-eager' <<<"$out")" 6
chk "no batch flag" "$(grep -c max-num-batched-tokens <<<"$out")" 0
echo "== old interface without KEY and legacy EAGER_FLAG"
out=$(run MODEL=$FAKE SERVED_NAME=x NREP=3 TPE=4 EAGER_FLAG=--enforce-eager)
chk "3 engines" "$(grep -c '^DRY' <<<"$out")" 3
chk "legacy eager honoured" "$(grep -c -- '--enforce-eager' <<<"$out")" 3
out=$(run MODEL=$FAKE SERVED_NAME=x NREP=3 TPE=4 EAGER_FLAG= XPUGRAPH=1)
chk "legacy graph honoured" "$(grep -c -- '--enforce-eager' <<<"$out")" 0
echo "== caller overrides beat the key"
out=$(run KEY=gpt-oss-20b NREP=2 TPE=1)
chk "override NREP" "$(grep -c '^DRY' <<<"$out")" 2
echo "== drafter is opt-in"
out=$(run KEY=laguna-xs-2.1)
chk "no speculative config by default" "$(grep -c speculative-config <<<"$out")" 0
out=$(run KEY=laguna-xs-2.1 'SPEC={"method":"ngram","num_speculative_tokens":3}')
chk "SPEC adds speculative config" "$(grep -c -- '--speculative-config' <<<"$out")" 6
echo "== per-key defaults: unverified key is eager, verified key is graph, ultra uses 4096 batch / 8 seqs, nano has prefix caching"
out=$(run KEY=granite-4.2-30b)
chk "unverified key defaults to eager" "$(grep -c -- '--enforce-eager' <<<"$out")" 6
out=$(run KEY=granite-4.2-30b EAGER=0)
chk "EAGER=0 forces graph on an unverified key" "$(grep -c -- '--enforce-eager' <<<"$out")" 0
out=$(run KEY=gpt-oss-20b)
chk "verified key is graph" "$(grep -c -- '--enforce-eager' <<<"$out")" 0
out=$(run KEY=nemotron-3-ultra-int4)
chk "ultra batch 4096" "$(grep -c -- '--max-num-batched-tokens 4096' <<<"$out")" 1
chk "ultra max-num-seqs 8" "$(grep -c -- '--max-num-seqs 8 ' <<<"$out")" 1
out=$(run KEY=nemotron-3-nano)
chk "nano prefix caching on" "$(grep -c -- '--enable-prefix-caching' <<<"$out")" 6
out=$(run KEY=nemotron-3-nano PREFIX_CACHING=0)
chk "caller can turn prefix caching off" "$(grep -c -- '--enable-prefix-caching' <<<"$out")" 0
out=$(run KEY=nemotron-3-super)
chk "super: prefix caching on by default (measured)" "$(grep -c -- '--enable-prefix-caching' <<<"$out")" 1
out=$(run KEY=nemotron-3-ultra-int4)
chk "ultra: prefix caching on by default (measured)" "$(grep -c -- '--enable-prefix-caching' <<<"$out")" 1
out=$(run KEY=trinity-mini)
chk "trinity-mini: graph by default (measured 2.7x)" "$(grep -c -- '--enforce-eager' <<<"$out")" 0
out=$(run KEY=olmo-3.1-32b-think)
chk "olmo think: eager by default (graph measured slower)" "$(grep -c -- '--enforce-eager' <<<"$out")" 6
out=$(run KEY=gpt-oss-120b)
chk "gpt-oss-120b is verified now: graph" "$(grep -c -- '--enforce-eager' <<<"$out")" 0
exit $fail
