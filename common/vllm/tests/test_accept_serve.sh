#!/usr/bin/env bash
# Test of common/vllm/accept_serve.sh against mock engines and the real load balancer (no GPU): all four client modes, REPEATS, PROMPT_MODE,
# the functional check, and the ACCEPT_JSON summary. Everything runs in a temporary copy of the scripts.
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
SRC=$PWD; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT; fail=0
chk() { if [ "$2" = "$3" ]; then echo "PASS $1"; else echo "FAIL $1: got [$2] want [$3]"; fail=1; fi; }
R=$T/repo; mkdir -p $R/common/vllm $R/common/serve $R/logs
cp common/env.sh common/lib.sh $R/common/; cp common/vllm/models.sh common/vllm/accept_serve.sh $R/common/vllm/
cp common/serve/chat_check.py common/serve/bench_client.py common/serve/lb.py common/serve/tests/mock_openai_server.py $R/common/serve/
cat > $R/common/vllm/serve_api.sh <<SA
#!/usr/bin/env bash
source "\$REPO/common/env.sh"
MOCK=mock_openai_server.py
P=(); for i in 0 1 2 3 4 5; do python3 "\$REPO/common/serve/\$MOCK" \$((\${BASE_PORT}+i)) & P+=(\$!); done
sleep 1
python3 "\$REPO/common/serve/lb.py" --host 127.0.0.1 --port \${LB_PORT} --backends \$(for i in 0 1 2 3 4 5; do printf 'http://127.0.0.1:%s ' \$((\${BASE_PORT}+i)); done) --policy rr & P+=(\$!)
trap 'kill \${P[@]} 2>/dev/null' EXIT; sleep 1
printf 'node=x\nip=127.0.0.1\nurl=http://127.0.0.1:%s/v1\nmodel=mockmodel\njob=none\nstarted=now\n' \${LB_PORT} > "\${ENDPOINT_FILE:-\$LOGS/ENDPOINT.txt}"
wait
SA
chmod +x $R/common/vllm/*.sh
sed -i 's#^vllm_env$#vllm_env() { :; }; vllm_env#' $R/common/vllm/accept_serve.sh
free_port() { python3 -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1]); s.close()"; }
LB_PORT=$(free_port); BASE_PORT=$(python3 -c "
import socket
for p in range(20100, 29000, 10):
    ok=True
    for q in range(p, p+6):
        s=socket.socket()
        try: s.bind(('127.0.0.1',q))
        except OSError: ok=False
        s.close()
    if ok: print(p); break")
out=$(REPO=$R LOGS=$R/logs LB_PORT=$LB_PORT BASE_PORT=$BASE_PORT FWPY=python3 KEY=laguna-xs-2.1 LEVELS="1 2" MAXTOK=8 MODES="lb direct lblong directlong" REPS=2 REPEATS=2 PROMPT_MODE=same TOOLS=1 TAG=t LOAD_TIMEOUT=60 bash $R/common/vllm/accept_serve.sh 2>&1)
chk "functional check ran" "$(grep -c '^CHECK_JSON=' <<<"$out")" 1
chk "chat/JSON/tool checks all ok" "$(grep '^CHECK_JSON=' <<<"$out" | python3 -c "import sys,json; d=json.loads(sys.stdin.read().split('=',1)[1]); print(all(v.get('ok') for k,v in d.items() if isinstance(v,dict)))")" True
chk "rows: 2 levels x 4 modes x 2 repeats" "$(grep -c '^MODE_ROW=' <<<"$out")" 16
chk "repeat tokens present" "$(grep -c 'REPEAT=2 ' <<<"$out")" 8
summary=$(grep '^ACCEPT_JSON=' <<<"$out" | python3 -c "
import sys,json
d=json.loads(sys.stdin.read().split('=',1)[1]); r=d['rows']
print(len(r), sorted({x['mode'] for x in r}), sorted({x['repeat'] for x in r}), sorted({x['client_concurrency'] for x in r}))")
chk "summary carries all rows, modes, repeats and client concurrencies (6 engines x level)" "$summary" "16 ['direct', 'directlong', 'lb', 'lblong'] [1, 2] [6, 12]"
chk "no row errors" "$(grep -c ROW_ERR <<<"$out")" 0
chk "per-run endpoint file used, shared ENDPOINT.txt untouched" "$( [ -f $R/logs/t_ENDPOINT.txt ] && [ ! -f $R/logs/ENDPOINT.txt ] && echo yes || echo no )" yes
# a stale / foreign endpoint file must not count as ready: pre-create it, and make the mock serve_api delay the engines; measurement must still wait for health
R2=$T/repo2; cp -r $R $R2; rm -rf $R2/logs; mkdir -p $R2/logs
sed -i 's#^P=();#sleep 12; P=();#' $R2/common/vllm/serve_api.sh
printf 'node=foreign\nip=1.2.3.4\nurl=http://1.2.3.4:8000/v1\nmodel=mockmodel\n' > $R2/logs/t2_ENDPOINT.txt
out2=$(REPO=$R2 LOGS=$R2/logs LB_PORT=$LB_PORT BASE_PORT=$BASE_PORT FWPY=python3 KEY=laguna-xs-2.1 LEVELS="1" MAXTOK=8 MODES="lb" TOOLS=1 TAG=t2 LOAD_TIMEOUT=90 bash $R2/common/vllm/accept_serve.sh 2>&1)
chk "foreign endpoint file is replaced, run still measures" "$(grep -c '^MODE_ROW=' <<<"$out2")" 1
chk "no row errors after the delayed start" "$(grep -c ROW_ERR <<<"$out2")" 0
exit $fail
