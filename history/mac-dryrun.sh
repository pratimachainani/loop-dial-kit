#!/bin/bash
# Early Mac attempt (dropped for Kaggle). Run from the repo root:  bash history/mac-dryrun.sh
# Writes everything to ./out/
O="$(pwd)/out"; mkdir -p "$O"
MODEL="ggml-org/TML-d24-varloop-research-GGUF:IQ4_NL"; PORT=8089
log(){ echo "[$(date '+%H:%M:%S')] $*" | tee -a "$O/run.log"; }
log "== system"
{ sw_vers; sysctl hw.memsize hw.model iogpu.wired_limit_mb 2>/dev/null; df -h "$HOME" | tail -1; } > "$O/system.txt" 2>&1
log "== llama.cpp"
if ! command -v llama-server >/dev/null; then
  log "installing llama.cpp with Homebrew"; T0=$(date +%s); brew install llama.cpp >> "$O/install.log" 2>&1; log "install took $(( $(date +%s)-T0 ))s"
fi
llama-server --version > "$O/version.txt" 2>&1
for N in 1 3 5; do
  log "== passes=$N: starting server (first start downloads ~17.6GB)"
  T0=$(date +%s)
  llama-server -hf "$MODEL" --override-kv inkling2_loop.loop.count=int:$N -ngl 99 -c 8192 -fa on --jinja --port $PORT > "$O/server-p$N.log" 2>&1 &
  PID=$!
  until curl -s "localhost:$PORT/health" | grep -q '"ok"'; do
    if ! kill -0 $PID 2>/dev/null; then log "server died at passes=$N, see server-p$N.log"; break; fi
    sleep 5
  done
  log "passes=$N ready after $(( $(date +%s)-T0 ))s"
  memory_pressure -Q > "$O/mem-p$N.txt" 2>&1; ps -o rss=,vsz= -p $PID >> "$O/mem-p$N.txt" 2>&1
  for f in "$D"/prompts/*.txt; do
    id=$(basename "$f" .txt)
    body=$(python3 -c 'import json,sys;print(json.dumps({"messages":[{"role":"user","content":open(sys.argv[1]).read()}],"temperature":0,"seed":7,"max_tokens":6000}))' "$f" 2>/dev/null)
    [ -z "$body" ] && body=$(printf '{"messages":[{"role":"user","content":"%s"}],"temperature":0,"seed":7,"max_tokens":6000}' "$(tr '\n' ' ' < "$f" | sed 's/"/\\"/g')")
    T1=$(date +%s)
    curl -s --max-time 1200 "localhost:$PORT/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" > "$O/p$N-$id.json"
    log "passes=$N $id done in $(( $(date +%s)-T1 ))s"
  done
  kill $PID; wait $PID 2>/dev/null; sleep 3
done
log "== DONE. Run finished."
