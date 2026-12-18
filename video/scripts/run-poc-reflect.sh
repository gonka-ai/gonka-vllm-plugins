#!/bin/bash
# run-poc-reflect.sh: stop node B, restart node A (compiled) with the current code, test PoC with reflections.
cd /home/ubuntu/gv
[ -f omni-node-b.pid ] && kill $(cat omni-node-b.pid) 2>/dev/null
[ -f omni-node.pid ] && kill $(cat omni-node.pid) 2>/dev/null
sleep 10
(
  export HF_HOME=/home/ubuntu/gv/hf LD_LIBRARY_PATH=/home/ubuntu/gv/venv-omni/lib/python3.12/site-packages/nvidia/cu13/lib
  export GONKA_VIDEO_STORE=/home/ubuntu/gv/store-omni GONKA_VIDEO_THRESHOLDS=/home/ubuntu/gv/results/e2e/thresholds_xhw.json
  export GONKA_VIDEO_SECRET=5eed5eed5eed5eed
  nohup venv-omni/bin/python -m gonka_video.serve --model /home/ubuntu/gv/models/wan21-1.3b --dtype auto \
    --port 5001 --host 0.0.0.0 --worker-extension-cls gonka_poc.worker.PoCWorkerExtension --scheduling-policy priority \
    --diffusion-attention-backend TORCH_SDPA --max-num-seqs 1 > logs/omni-node.log 2>&1 &
  echo $! > omni-node.pid
)
for i in $(seq 1 180); do curl -s -m 3 -o /dev/null localhost:5001/health && break; kill -0 $(cat omni-node.pid) 2>/dev/null || break; sleep 5; done
if curl -s -m 3 -o /dev/null localhost:5001/health; then
  echo "NODE-UP $(date -u +%T)"
  HF_HOME=/home/ubuntu/gv/hf venv/bin/python -u work/test-poc-reflect.py http://127.0.0.1:5001 2>&1 | grep --line-buffered -v -E "it/s\]|Loading|Warning|deprecate\("
else
  echo "NODE-FAILED"; grep -E "Error|error:|Traceback" logs/omni-node.log | tail -8 | cut -c1-240
fi
echo "POC-REFLECT-END $(date -u +%T)"
