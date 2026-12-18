#!/bin/bash
# run-two-nodes.sh: node A (port 5001, compiled, already running) is validated by node B (port 5002,
# started here with the given extra options).   run-two-nodes.sh TAG [options for node B...]
cd /home/ubuntu/gv
tag=$1; shift
[ -f omni-node-b.pid ] && kill $(cat omni-node-b.pid) 2>/dev/null && sleep 8
(
  export HF_HOME=/home/ubuntu/gv/hf LD_LIBRARY_PATH=/home/ubuntu/gv/venv-omni/lib/python3.12/site-packages/nvidia/cu13/lib
  export GONKA_VIDEO_STORE=/home/ubuntu/gv/store-omni-b GONKA_VIDEO_THRESHOLDS=/home/ubuntu/gv/results/e2e/thresholds_xhw.json
  export GONKA_VIDEO_SECRET=b0b0b0b0b0b0b0b0
  nohup venv-omni/bin/python -m gonka_video.serve --model /home/ubuntu/gv/models/wan21-1.3b --dtype auto \
    --port 5002 --host 0.0.0.0 --diffusion-attention-backend TORCH_SDPA --max-num-seqs 1 "$@" > logs/omni-node-b.log 2>&1 &
  echo $! > omni-node-b.pid
)
for i in $(seq 1 180); do curl -s -m 3 -o /dev/null localhost:5002/health && break; kill -0 $(cat omni-node-b.pid) 2>/dev/null || break; sleep 5; done
if curl -s -m 3 -o /dev/null localhost:5002/health && curl -s -m 3 -o /dev/null localhost:5001/health; then
  echo "NODE-B-UP $(date -u +%T) options: $*"
  venv/bin/python -u work/test-two-nodes.py http://127.0.0.1:5001 http://127.0.0.1:5002 results/two-nodes.jsonl "$tag" 2>&1
else
  echo "NODE-B-FAILED"; grep -E "Error|error:|Traceback|unrecognized" logs/omni-node-b.log | tail -8 | cut -c1-240
fi
echo "TWO-NODES-END $(date -u +%T)"
