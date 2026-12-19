#!/usr/bin/env bash
# A/B one configuration: bench/ab.sh <label> [VAR=value ...]   (VARs override .env)
# Recreates the container, waits for readiness, gates on the smoke test, then appends
# decode (c=1, c=4) and prefill numbers to results/ab.log.
set -uo pipefail
cd "$(dirname "$0")/.."
label=$1; shift
log=results/ab.log
env "$@" docker compose up -d --force-recreate >/dev/null 2>&1
ok=0
for i in $(seq 1 120); do
  sleep 10
  st=$(docker inspect -f "{{.State.Status}}" elena 2>/dev/null)
  [ "$st" != running ] && break
  docker compose logs --no-color elena 2>&1 | grep -q 'Uvicorn running' && { ok=1; break; }
done
{
  echo "=== $(date '+%F %T') $label :: $*"
  if [ $ok != 1 ]; then
    echo "FAILED to start ($st)"; docker compose logs --no-color elena 2>&1 | grep -E 'Error|error:|Traceback' | tail -5
    exit 1
  fi
  echo "startup $((i * 10))s; $(docker compose logs --no-color elena 2>&1 | grep -oE 'KV Cache is allocated.*#tokens: [0-9]+' | head -1 | grep -oE '#tokens: [0-9]+')"
  smoke=$(python3 bench/smoke.py 2>&1)
  echo "$smoke" | grep -q "Q1 answer   : 80" && echo "$smoke" | grep -q "get_weather" && echo "smoke: PASS" || { echo "smoke: FAIL"; echo "$smoke" | head -5; }
  python3 bench/decode.py 1 4
  python3 bench/prefill.py
} 2>&1 | tee -a "$log"
