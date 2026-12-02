#!/usr/bin/env bash
# Repository checks. No GPU, no queue, no network, no downloads. Run before every commit:   common/tools/check.sh [--fast]
#   --fast skips the slow mock-server tests (load balancer, session client).
# Exit status 0 = every check passed. Each failure prints one line starting with FAIL.
#
# What it checks
#   1  syntax            bash -n on every tracked .sh/.pbs, python compile of every tracked .py (except vendored trees)
#   2  paths             every repo path named in a tracked script or PBS file exists; no hard-coded user paths outside archive/
#   3  models.sh         every key parses, sets the fields serve_api.sh needs, and is documented in docs/MODELS.md; a trailing
#                        comment inside a case arm is caught (it swallows the ';;')
#   4  PBS headers       every .pbs has -A, -q, a walltime and a select line
#   5  tests             dry-run engine and serve tests, mock load-balancer test, session client smoke test
#   6  guard             no reference to the separate accuracy-benchmark project in any tracked file, path or commit message
#   7  hygiene           no core dumps or job output files tracked; no large tracked files
set -u
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$REPO"
FAST=0; [ "${1:-}" = "--fast" ] && FAST=1
fails=0; checks=0
ok()   { checks=$((checks+1)); echo "ok   $1"; }
bad()  { checks=$((checks+1)); fails=$((fails+1)); echo "FAIL $1"; }
tracked() { git ls-files "$@" 2>/dev/null | grep -vE '^(sglang|sgl-kernel-xpu)(/|$)'; }
tracked_live() { tracked "$@" | grep -v '^docs/archive/'; }   # the archive holds historical records (docs/archive/README.md), never run: no path or header rules apply to it

echo "== 1 syntax"
n=0; b=0
while IFS= read -r f; do [ -f "$f" ] || continue; n=$((n+1)); bash -n "$f" 2>/tmp/check_err.$$ || { bad "bash -n $f: $(head -1 /tmp/check_err.$$)"; b=$((b+1)); }; done < <(tracked '*.sh' '*.pbs')
[ $b -eq 0 ] && ok "bash -n on $n shell/PBS files"
n=0; b=0
while IFS= read -r f; do [ -f "$f" ] || continue; n=$((n+1)); python3 - "$f" 2>/tmp/check_err.$$ <<'PY' || { bad "python compile $f: $(tail -1 /tmp/check_err.$$)"; b=$((b+1)); }
import sys, ast
ast.parse(open(sys.argv[1]).read(), sys.argv[1])
PY
done < <(tracked '*.py')
[ $b -eq 0 ] && ok "python syntax on $n files"
rm -f /tmp/check_err.$$

echo "== 2 paths"
miss=0
while IFS= read -r f; do
  [ -f "$f" ] || continue
  while IFS= read -r r; do
    case "$r" in *'$'*|*'*'*|*'<'*) continue ;; esac
    [ -e "$r" ] || { bad "$f names a path that does not exist: $r"; miss=$((miss+1)); }
  done < <(grep -vE "^\s*#.*(a|b)\.txt" "$f" | grep -oE "\b(common|gpt-oss-120b|laguna-s-2\.1|nemotron-[a-z0-9.-]+|inkling|beam-1\.0|muse-spark-open|docs)/[A-Za-z0-9_./-]+\.(sh|py|pbs|patch|txt|env|md)\b" | sort -u | grep -vE "/(logs|data)/|env\.local\.sh")
done < <(tracked_live '*.sh' '*.pbs')
[ $miss -eq 0 ] && ok "every repo path named in a script exists"
hard=$(git grep -lE "/lus/flare/projects/[A-Za-z]+/[a-z]+/workdir" -- '*.sh' '*.pbs' '*.py' ':!sglang' ':!sgl-kernel-xpu' ':!docs/archive' 2>/dev/null | grep -v "^common/env.local.sh.example$")
if [ -z "$hard" ]; then ok "no hard-coded user paths outside archive/"; else for f in $hard; do bad "hard-coded user path in $f"; done; fi

echo "== 3 models.sh"
if bash -c 'source common/env.sh >/dev/null 2>&1; source common/vllm/models.sh' 2>/dev/null; then ok "models.sh sources"; else bad "models.sh does not source"; fi
keys=$(grep -oE "^    [a-z0-9][a-z0-9.-]*\) " common/vllm/models.sh | tr -d ' )')
nk=0
for k in $keys; do
  nk=$((nk+1))
  out=$(bash -c "source common/env.sh >/dev/null 2>&1; source common/vllm/models.sh; cfg $k >/dev/null 2>&1 || exit 9
    for v in MODEL SERVED NREP TPE KVGIB GRAPH_VERIFIED BATCHED_KEY MNS_KEY; do [ -n \"\${!v:-}\" ] || { echo missing \$v; exit 8; }; done; echo \"\$MODEL\"" 2>&1)
  rc=$?
  [ $rc -ne 0 ] && { bad "models.sh key $k: cfg failed or field missing ($out)"; continue; }
  grep -q "\`$k\`" docs/MODELS.md || bad "models.sh key $k is not documented in docs/MODELS.md"
done
[ $nk -gt 0 ] && ok "$nk model keys checked for fields and documentation"
# an inline '# comment' after a case-arm assignment swallows the ';;' that ends the arm
if grep -nE "^[^#]*\) .*#.*;;\s*$" common/vllm/models.sh | grep -vE "^\s*[0-9]+:\s*#" | grep -qE "#[^\"']*;;\s*$"; then
  c=$(grep -nE "^    [a-z0-9][a-z0-9.-]*\) .*#" common/vllm/models.sh | head -1); bad "models.sh has an inline comment on a case-arm line that may swallow ';;': $c"
else ok "no inline comment swallows a case terminator"; fi

echo "== 4 PBS headers"
b=0
while IFS= read -r f; do
  for pat in "^#PBS -A " "^#PBS -q " "^#PBS -l walltime=" "^#PBS -l select="; do
    [ "$pat" = "^#PBS -l walltime=" ] && grep -q "walltime is given on the qsub line" "$f" && continue
    grep -qE "$pat" "$f" || { bad "$f lacks a header matching '$pat'"; b=$((b+1)); }
  done
done < <(tracked_live '*.pbs')
[ $b -eq 0 ] && ok "every PBS file has account, queue, walltime and select"

echo "== 5 tests"
for t in common/vllm/tests/test_engines.sh common/vllm/tests/test_serve_api.sh $( [ $FAST -eq 0 ] && echo common/vllm/tests/test_accept_serve.sh ); do
  [ -f "$t" ] || continue
  out=$(bash "$t" 2>&1); np=$(grep -c '^PASS' <<<"$out"); nf=$(grep -c '^FAIL' <<<"$out")
  if [ "$nf" -eq 0 ] && [ "$np" -gt 0 ]; then ok "$t: $np pass"; else bad "$t: $nf failed ($(grep '^FAIL' <<<"$out" | head -2 | tr '\n' ';'))"; fi
done
if [ $FAST -eq 0 ]; then
  if [ -f common/serve/tests/test_lb.py ]; then
    out=$(timeout 280 python3 common/serve/tests/test_lb.py 2>&1); nf=$(grep -c '^FAIL' <<<"$out"); np=$(grep -c '^PASS' <<<"$out")
    if [ "$nf" -eq 0 ] && [ "$np" -gt 0 ]; then ok "load balancer mock tests: $np pass"; else bad "load balancer mock tests: $nf failed ($(grep '^FAIL' <<<"$out" | head -2 | tr '\n' ';'))"; fi
  fi
  if [ -f common/tools/tests_tools.py ]; then
    out=$(timeout 60 python3 common/tools/tests_tools.py 2>&1); if grep -q "ALL PASS" <<<"$out"; then ok "table tools: $(grep -c '^PASS' <<<"$out") pass"; else bad "table tools test: $(grep '^FAIL' <<<"$out" | head -2 | tr '\n' ';')"; fi
  fi
  if [ -f common/serve/tests/test_session_bench.py ]; then
    out=$(timeout 120 python3 common/serve/tests/test_session_bench.py 2>&1); if grep -q "ALL PASS" <<<"$out"; then ok "session client smoke test"; else bad "session client smoke test: $(tail -2 <<<"$out" | tr '\n' ' ')"; fi
  fi
else echo "skip slow mock tests (--fast)"; fi

echo "== 6 guard"
pat='avid|TASK[12]|rovi-anl'
g=$(git grep -liE "$pat" -- . ':!sglang' ':!sgl-kernel-xpu' ':!common/tools/check.sh' 2>/dev/null)
if [ -z "$g" ]; then ok "no reference to the accuracy-benchmark project in tracked files"; else for f in $g; do bad "forbidden reference in $f"; done; fi
p=$(git ls-files | grep -iE "avid" | grep -v llavavid)
[ -z "$p" ] && ok "no tracked path names it" || bad "tracked path names it: $p"
# Commit 7fa9dcc (2026-11-19, before this campaign) names "TASK2" once in its message; rewriting it would need another force-push, so it is the one allowed exception.
m=0; for c in $(git log --all --format=%H 2>/dev/null); do
  [ "${c#7fa9dcc}" != "$c" ] && continue
  git log -1 --format=%B "$c" | grep -qiE "$pat" && m=$((m+1))
done
[ "$m" -eq 0 ] && ok "no commit message mentions it (7fa9dcc allowed)" || bad "$m commit message(s) mention it"
if [ -n "${CHECK_HISTORY:-}" ]; then
  h=$(git log --all --name-only --format= 2>/dev/null | grep -iE "avid" | grep -vc llavavid); [ "$h" -eq 0 ] && ok "no path in history names it" || bad "$h path(s) in history name it"
fi

echo "== 7 hygiene"
c=$(git ls-files | grep -E "(^|/)core\.[a-z0-9]+\.[0-9]+$|\.o[0-9]{6,}$"); [ -z "$c" ] && ok "no core dumps or job outputs tracked" || bad "core dump or job output tracked: $(head -3 <<<"$c" | tr '\n' ' ')"
big=$(git ls-files -z | xargs -0 ls -l 2>/dev/null | awk '$5>1500000 {print $9" "$5}' | grep -vE "^(sglang|sgl-kernel-xpu)" | head -3)
[ -z "$big" ] && ok "no tracked file over 1.5 MB" || bad "large tracked file: $big"

echo
if [ $fails -eq 0 ]; then echo "ALL $checks CHECKS PASSED"; exit 0; else echo "$fails of $checks CHECKS FAILED"; exit 1; fi
