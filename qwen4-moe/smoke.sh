#!/bin/bash
# AEON qwen4 image smoke on gb10-03. Runs detached; writes ~/q4rebuild/smoke/*.  Creates/removes only
# containers named q4smoke-*.
set -u
IMG=aeon-vllm-ultimate:2026-12-07-v0.33.0-omni-dflash2-ngram-disk-qwen4
OUT=~/q4rebuild/smoke; mkdir -p $OUT ~/q4rebuild/ple-q4 ~/q4rebuild/ple-fn
PORT=18410
log(){ echo "[$(date '+%F %T %Z')] $*" | tee -a $OUT/smoke.log; }
memguard(){ # $1 container; stop it if MemAvailable < 20 GiB or disk >= 95%
  while docker ps -q -f name=^$1$ | grep -q .; do
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); d=$(df --output=pcent / | tail -1 | tr -dc 0-9)
    if [ "$a" -lt 20 ] || [ "$d" -ge 95 ]; then log "MEMGUARD: avail ${a}GiB disk ${d}% -> stopping $1"; docker rm -f $1 >/dev/null; fi
    sleep 2; done; }
wait_up(){ # $1 container  $2 timeout s
  for i in $(seq 1 $2); do
    curl -sf localhost:$PORT/health >/dev/null && return 0
    docker ps -q -f name=^$1$ | grep -q . || return 1; sleep 1; done; return 1; }
chat(){ # $1 model $2 json-messages-extra -> prints content
  curl -s localhost:$PORT/v1/chat/completions -H 'Content-Type: application/json' -d "$2"; echo; }

# ---------- 1. Qwen4-35B-A3B stock + f009 LoRA ----------
C=q4smoke-qwen4; docker rm -f $C >/dev/null 2>&1
log "start $C"
docker run -d --name $C --gpus all --ipc host --shm-size 16g -p $PORT:8000 \
  -v ~/aeon-models/Qwen__Qwen4-35B-A3B:/model:ro -v ~/q4rebuild/f009-adapter:/adapters/f009:ro -v ~/q4rebuild/ple-q4:/ple \
  --entrypoint vllm $IMG serve /model --served-model-name q4-stock --trust-remote-code --language-model-only \
  --engram-config '{"cpu_offload":true}' --gpu-memory-utilization 0.72 --max-model-len 32768 --max-num-seqs 16 \
  --enable-prefix-caching --enable-lora --max-lora-rank 8 --max-loras 1 --lora-modules f009=/adapters/f009 \
  --reasoning-parser qwen4 --tool-call-parser qwen4 --enable-auto-tool-choice \
  --override-generation-config '{"repetition_penalty":1.0}' --host 0.0.0.0 --port 8000 > /dev/null
memguard $C & MG=$!
if wait_up $C 2400; then
  log "$C healthy"
  for M in q4-stock f009; do
    chat $M '{"model":"'$M'","messages":[{"role":"user","content":"What is the capital of Japan? Answer in one word."}],"max_tokens":64,"temperature":0,"repetition_penalty":1.0,"chat_template_kwargs":{"enable_thinking":false}}' > $OUT/q4_${M}_nothink.json
    chat $M '{"model":"'$M'","messages":[{"role":"user","content":"A shop sells pens at $3 each. Maya has $20 and buys as many pens as she can. How much money is left? Think step by step."}],"max_tokens":2048,"temperature":0,"repetition_penalty":1.0}' > $OUT/q4_${M}_think.json
    chat $M '{"model":"'$M'","messages":[{"role":"user","content":"What is the weather in Paris right now?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"max_tokens":512,"temperature":0,"repetition_penalty":1.0}' > $OUT/q4_${M}_tool.json
  done
  # APC check: same long prompt twice
  P=$(python3 -c "print('Summarize: '+' '.join(['the quick brown fox jumps over the lazy dog']*300))")
  for i in 1 2; do s=$(date +%s.%N); chat q4-stock '{"model":"q4-stock","messages":[{"role":"user","content":"'"$P"'"}],"max_tokens":16,"temperature":0}' >/dev/null; echo "apc_run$i $(echo "$(date +%s.%N)-$s"|bc)" >> $OUT/q4_apc.txt; done
  python3 - <<'PY' > $OUT/q4_speed.txt
import json,time,urllib.request
def run(m):
    b=json.dumps({"model":m,"messages":[{"role":"user","content":"Write a 300 word story about a lighthouse keeper."}],"max_tokens":400,"temperature":0,"repetition_penalty":1.0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:18410/v1/chat/completions",b,{"Content-Type":"application/json"})))
    n=r["usage"]["completion_tokens"]; print(m, n, "tok", round(n/(time.time()-t),1), "tok/s")
for m in ("q4-stock","f009"): run(m)
PY
  curl -s localhost:$PORT/metrics | grep -E "prefix_cache_(hits|queries)_total" >> $OUT/q4_apc.txt
  log "qwen4 probes done"
else log "$C FAILED to come up"; fi
docker logs $C > $OUT/q4_serve.log 2>&1; docker rm -f $C >/dev/null 2>&1; kill $MG 2>/dev/null
sleep 20

# ---------- 2. Flash-Next regression (Aeon3.8 NVFP4-MIXED, 1-Spark ngram-disk + DFlash2 k=3) ----------
C=q4smoke-fn; docker rm -f $C >/dev/null 2>&1
log "start $C"
docker run -d --name $C --gpus all --ipc host --shm-size 16g -p $PORT:8000 \
  -v ~/aeon-models/Aeon3.8-Flash-Next-Ultimate-NVFP4-MIXED:/model:ro -v ~/aeon-models/incoai__Qwen3.8-Flash-Next-DFlash2:/draft:ro -v ~/q4rebuild/ple-fn:/ple \
  --entrypoint vllm $IMG serve /model --trust-remote-code --served-model-name aeon-fn \
  --engram-config '{"cpu_offload":true}' --language-model-only \
  --reasoning-parser qwen3 --tool-call-parser qwen3_coder --enable-auto-tool-choice --enable-prefix-caching \
  --max-model-len 32768 --max-num-seqs 4 --gpu-memory-utilization 0.74 --max-num-batched-tokens 16384 \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":3}' \
  --override-generation-config '{"temperature":0.6,"top_p":0.95,"top_k":20,"presence_penalty":0.5,"repetition_penalty":1.0}' \
  --host 0.0.0.0 --port 8000 > /dev/null
memguard $C & MG=$!
if wait_up $C 3000; then
  log "$C healthy"
  chat aeon-fn '{"model":"aeon-fn","messages":[{"role":"user","content":"What is the capital of Japan? Answer in one word."}],"max_tokens":64,"temperature":0,"repetition_penalty":1.0,"chat_template_kwargs":{"enable_thinking":false}}' > $OUT/fn_nothink.json
  chat aeon-fn '{"model":"aeon-fn","messages":[{"role":"user","content":"What is the weather in Paris right now?"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"max_tokens":512,"temperature":0,"repetition_penalty":1.0,"chat_template_kwargs":{"enable_thinking":false}}' > $OUT/fn_tool.json
  log "fn probes done"
else log "$C FAILED to come up"; fi
docker logs $C > $OUT/fn_serve.log 2>&1; docker rm -f $C >/dev/null 2>&1; kill $MG 2>/dev/null

# ---------- 3. audio resample gate in the final image (GPU-less) ----------
docker run --rm --entrypoint python $IMG /opt/aeon/gates/gates.py > $OUT/gates_final.log 2>&1; echo "gates exit $?" >> $OUT/gates_final.log
docker run --rm --entrypoint python $IMG /opt/aeon/gates/qwen4_gate.py >> $OUT/gates_final.log 2>&1; echo "qwen4 gate exit $?" >> $OUT/gates_final.log
docker image inspect $IMG --format '{{.Size}} layers={{len .RootFS.Layers}}' > $OUT/image.txt
log SMOKE_DONE
