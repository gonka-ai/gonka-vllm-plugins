#!/bin/bash
# restart-omni-node.sh: (re)start the video node with MLNode's command line and run the HTTP test.
cd /home/ubuntu/gv
[ -f omni-node.pid ] && kill $(cat omni-node.pid) 2>/dev/null && sleep 8
export HF_HOME=/home/ubuntu/gv/hf
(
  export LD_LIBRARY_PATH=/home/ubuntu/gv/venv-omni/lib/python3.12/site-packages/nvidia/cu13/lib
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
  venv/bin/python -u work/test-omni-node.py http://127.0.0.1:5001 results/omni-node-test.json 2>&1 | grep --line-buffered -v -E "it/s\]|Loading|FutureWarning|deprecate\("
else
  echo "NODE-FAILED"; grep -E "Error|error:|Traceback|unrecognized" logs/omni-node.log | tail -12 | cut -c1-240
fi
echo "NODE-TEST-END $(date -u +%T)"
