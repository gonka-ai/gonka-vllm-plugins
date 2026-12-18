#!/bin/bash
# run-bench.sh: after the e2e run frees the GPU, time B simultaneous Wan 2.1 1.3B requests on stock
# Diffusers, on the videoval executor, and on vLLM-Omni 0.34 with request-level batching.
cd /home/ubuntu/gv
until grep -q "RUN-ALL-DONE" logs/run-all.log; do sleep 15; done
export HF_HOME=/home/ubuntu/gv/hf
venv/bin/python -u work/bench-diffusers.py stock 2>&1 | grep -E "^BENCH|^torch|Error|Traceback"
venv/bin/python -u work/bench-diffusers.py videoval 2>&1 | grep -E "^BENCH|^torch|Error|Traceback"
export LD_LIBRARY_PATH=/home/ubuntu/gv/venv-omni/lib/python3.12/site-packages/nvidia/cu13/lib
export VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600
nohup venv-omni/bin/vllm serve /home/ubuntu/gv/models/wan21-1.3b --omni --port 8091 \
  --max-num-seqs 8 --request-batch-max-wait-ms 300 > logs/omni-serve.log 2>&1 &
echo $! > omni.pid
for i in $(seq 1 180); do curl -s -m 3 -o /dev/null localhost:8091/health && break; kill -0 $(cat omni.pid) 2>/dev/null || break; sleep 5; done
PROMPTS=("A red fox running through deep snow in a pine forest, golden hour, cinematic"
 "Aerial shot of waves breaking on a black sand beach, slow motion"
 "A barista pouring latte art in a busy cafe, shallow depth of field"
 "Time-lapse of clouds moving over a mountain ridge at sunrise"
 "A robot arm assembling a watch on a workbench, macro shot"
 "Two children flying a kite on a windy hill, handheld camera"
 "A sailboat crossing a calm bay at dusk, wide shot"
 "Close-up of rain drops falling on a window with city lights behind")
one() {  # frames index tag
  curl -s -m 3600 -X POST localhost:8091/v1/videos/sync -D /tmp/omni-h-$3.txt -o /tmp/omni-$3.mp4 \
    -F "prompt=${PROMPTS[$2]}" -F "negative_prompt=blurry, low quality, static, distorted, watermark, text" \
    -F "size=832x480" -F "num_frames=$1" -F "fps=16" -F "num_inference_steps=50" \
    -F "guidance_scale=5.0" -F "flow_shift=3.0" -F "seed=$2"
}
if curl -s -m 3 -o /dev/null localhost:8091/health; then
  echo "OMNI-UP $(date -u +%T)"
  one 17 0 warm; echo "warmup: $(head -1 /tmp/omni-h-warm.txt | tr -d '\r') $(grep -i x-inference-time-s /tmp/omni-h-warm.txt | tr -d '\r')"
  for cfg in "33 1" "33 2" "33 4" "33 8" "81 1" "81 4"; do
    set -- $cfg; frames=$1; b=$2
    t0=$(date +%s.%N)
    for i in $(seq 0 $((b - 1))); do one $frames $i "$frames-$b-$i" & done
    wait
    t1=$(date +%s.%N)
    wall=$(echo "$t1 - $t0" | bc)
    ok=$(grep -l "200" /tmp/omni-h-$frames-$b-*.txt 2>/dev/null | wc -l)
    inf=$(grep -h -i x-inference-time-s /tmp/omni-h-$frames-$b-*.txt | tr -d '\r' | cut -d' ' -f2 | tr '\n' ' ')
    echo "BENCH vllm-omni frames $frames batch $b: ${wall}s, $(echo "scale=2; 60 * $b / $wall" | bc) videos/min, ok $ok/$b, per-request inference s: $inf, gpu MiB $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
  done
else
  echo "OMNI-FAILED"; grep -v -E "^\s*$" logs/omni-serve.log | tail -30 | cut -c1-220
fi
kill $(cat omni.pid) 2>/dev/null
echo "BENCH-DONE $(date -u +%T)"
