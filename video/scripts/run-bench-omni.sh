#!/bin/bash
# run-bench-omni.sh: B simultaneous Wan 2.1 1.3B requests on vLLM-Omni 0.34 with request-level
# batching. The node's driver (570) cannot run the CUDA 13 flash-attention kernels of the PyPI
# vLLM wheel, so attention goes through torch SDPA.
cd /home/ubuntu/gv
export HF_HOME=/home/ubuntu/gv/hf VLLM_OMNI_VIDEO_SYNC_TIMEOUT=3600
export LD_LIBRARY_PATH=/home/ubuntu/gv/venv-omni/lib/python3.12/site-packages/nvidia/cu13/lib
nohup venv-omni/bin/vllm serve /home/ubuntu/gv/models/wan21-1.3b --omni --port 8091 \
  --max-num-seqs 8 --request-batch-max-wait-ms 300 --diffusion-attention-backend TORCH_SDPA \
  > logs/omni-serve.log 2>&1 &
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
  one 33 0 warm; echo "warmup: $(head -1 /tmp/omni-h-warm.txt | tr -d '\r') $(grep -i x-inference-time-s /tmp/omni-h-warm.txt | tr -d '\r') bytes $(stat -c %s /tmp/omni-warm.mp4)"
  for cfg in "33 1" "33 2" "33 4" "33 8" "81 1" "81 4"; do
    set -- $cfg; frames=$1; b=$2
    t0=$(date +%s.%N)
    pids=""; for i in $(seq 0 $((b - 1))); do one $frames $i "$frames-$b-$i" & pids="$pids $!"; done
    wait $pids
    t1=$(date +%s.%N)
    wall=$(echo "$t1 - $t0" | bc)
    ok=$(grep -l " 200" /tmp/omni-h-$frames-$b-*.txt 2>/dev/null | wc -l)
    inf=$(grep -h -i x-inference-time-s /tmp/omni-h-$frames-$b-*.txt | tr -d '\r' | cut -d' ' -f2 | tr '\n' ' ')
    echo "BENCH vllm-omni frames $frames batch $b: ${wall}s, $(echo "scale=2; 60 * $b / $wall" | bc) videos/min, ok $ok/$b, per-request inference s: $inf, gpu MiB $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits)"
  done
else
  echo "OMNI-FAILED"; grep -E "Error|error|CUDA" logs/omni-serve.log | tail -8 | cut -c1-220
fi
kill $(cat omni.pid) 2>/dev/null
echo "BENCH-DONE $(date -u +%T)"
