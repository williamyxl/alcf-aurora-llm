set -u
TMPD=$(mktemp -d); trap 'rm -rf "$TMPD"' EXIT
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
source common/vllm/engines.sh
vllm_cache() { :; }; VLLM_BIN=/fake/vllm; MODEL=/m SERVED=m ENGINES_DRY=1 LOGDIR=$TMPD/el TAG=t
fail=0; chk() { if [ "$2" = "$3" ]; then echo "PASS $1"; else echo "FAIL $1: got [$2] want [$3]"; fail=1; fi; }
echo "== equal layout 6x2, tuned defaults"
export NREP=6 TPE=2 MML=16384 MNS=32 KVGIB=10 BATCHED=16384 PREFIX_CACHING=1 STAGGER=0; out=$( engines_start 2>&1 ); unset NREP TPE
chk "6 engines" "$(grep -c '^DRY' <<<"$out")" 6
chk "tiles of engine 3" "$(grep 'engine 3 ' <<<"$out" | grep -o 'tiles=[0-9,]*')" "tiles=6,7"
chk "ports" "$(grep -o 'port=[0-9]*' <<<"$out" | tr '\n' ' ')" "port=8001 port=8002 port=8003 port=8004 port=8005 port=8006 "
chk "graph: no enforce-eager" "$(grep -c enforce-eager <<<"$out")" 0
chk "16k batch flag" "$(grep -c -- '--max-num-batched-tokens 16384' <<<"$out")" 6
chk "prefix caching flag" "$(grep -c -- '--enable-prefix-caching' <<<"$out")" 6
chk "kv bytes" "$(grep -o -- '--kv-cache-memory-bytes [0-9]*' <<<"$out" | head -1)" "--kv-cache-memory-bytes 10737418240"
echo "== mixed layout 4 4 2 2, eager, no batch, no prefix cache"
export LAYOUT="4 4 2 2" EAGER=1 BATCHED= PREFIX_CACHING=0; out=$( engines_start 2>&1 ); unset LAYOUT EAGER
chk "tiles engine1" "$(grep 'engine 1 ' <<<"$out" | grep -o 'tiles=[0-9,]*')" "tiles=4,5,6,7"
chk "tiles engine3" "$(grep 'engine 3 ' <<<"$out" | grep -o 'tiles=[0-9,]*')" "tiles=10,11"
chk "eager flag" "$(grep -c -- '--enforce-eager' <<<"$out")" 4
chk "no batch flag" "$(grep -c max-num-batched-tokens <<<"$out")" 0
chk "no prefix flag" "$(grep -c enable-prefix-caching <<<"$out")" 0
echo "== layout over 12 tiles is rejected"
LAYOUT="8 8" STAGGER=0 engines_start >/dev/null 2>&1; chk "rc 3" "$?" 3
echo "== thread caps and graph env"
( NREP=1 TPE=2 STAGGER=0 engines_start >/dev/null 2>&1; chk "OMP cap" "$OMP_NUM_THREADS" 8; chk "graph env on" "${VLLM_XPU_ENABLE_XPU_GRAPH:-unset}" 1 )
( EAGER=1 NREP=1 TPE=2 STAGGER=0 engines_start >/dev/null 2>&1; chk "graph env off when eager" "${VLLM_XPU_ENABLE_XPU_GRAPH:-unset}" unset )
echo "== engines_wait: detects a dead engine and a timeout, passes when healthy"
( sleep 100 & dead=$!; kill $dead; wait $dead 2>/dev/null; ENG_URLS=(http://127.0.0.1:1); ENG_PIDS=($dead); ENG_TILES=(0,1); ENG_LOGS=(/dev/null); ENG_T0=$(date +%s); engines_wait 5 >/dev/null; chk "dead -> rc 4" "$?" 4 )
( sleep 30 & live=$!; ENG_URLS=(http://127.0.0.1:1); ENG_PIDS=($live); ENG_TILES=(0,1); ENG_LOGS=(/dev/null); ENG_T0=$(( $(date +%s) - 100 )); WAIT_POLL=1 engines_wait 5 >/dev/null; rc=$?; kill $live 2>/dev/null; chk "timeout -> rc 5" "$rc" 5 )
HP=$(python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1]); s.close()")
python3 - "$HP" <<'PY' &
import http.server, sys
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self): self.send_response(200); self.send_header("Content-Length", "2"); self.end_headers(); self.wfile.write(b"ok")
    def log_message(self, *a): pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
PY
srv=$!
for _ in $(seq 1 50); do curl -sf "http://127.0.0.1:$HP/health" >/dev/null 2>&1 && break; sleep 0.2; done
( sleep 30 & live=$!; ENG_URLS=(http://127.0.0.1:$HP); ENG_PIDS=($live); ENG_TILES=(0,1); ENG_LOGS=(/dev/null); ENG_T0=$(date +%s); engines_wait 20 >/dev/null; rc=$?; kill $live 2>/dev/null; chk "healthy -> rc 0" "$rc" 0 )
kill $srv 2>/dev/null
echo "== engine_start_one: per-variant tiles, env and arguments (JSON survives)"
out=$( MODEL=/m ENGINES_DRY=1 TAG=t engine_start_one v1 4 2 8305 $TMPD/x.log VLLM_XPU_ENABLE_XPU_GRAPH=1 FOO=bar -- --max-model-len 8192 --speculative-config '{"method":"mtp","num_speculative_tokens":3}' )
chk "tiles" "$(grep -o 'tiles=[0-9,]*' <<<"$out")" "tiles=4,5"
chk "port" "$(grep -o 'port=[0-9]*' <<<"$out" | head -1)" "port=8305"
chk "env list" "$(grep -o 'env=\[[^]]*\]' <<<"$out")" "env=[VLLM_XPU_ENABLE_XPU_GRAPH=1 FOO=bar]"
chk "json argument intact" "$(grep -c '{"method":"mtp","num_speculative_tokens":3}' <<<"$out")" 1
out=$( MODEL=/m ENGINES_DRY=1 TAG=t engine_start_one v2 0 1 8306 $TMPD/x.log -- --enforce-eager )
chk "no env" "$(grep -o 'env=\[[^]]*\]' <<<"$out")" "env=[]"
exit $fail
