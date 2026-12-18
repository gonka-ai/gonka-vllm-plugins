#!/bin/bash
# run-mlnode.sh: the released MLNode image (4.0.0-sigma5-cu12) with the video model process, then
# the test through MLNode's API. The vLLM-Omni environment and the plugin are mounted from the host.
IMG=ghcr.io/gonka-ai/mlnode:4.0.0-sigma5-cu12@sha256:9c4604e5c52c4c32f490c601141bbbb336aee8ecd3431c40666082cf7237cf01
cd /home/ubuntu/gv
sudo docker pull -q $IMG && echo "PULLED $(sudo docker image inspect $IMG --format '{{.Size}}' | awk '{printf "%.1f GB", $1/1e9}')"
df -h / | tail -1
sudo docker run --rm --entrypoint sh $IMG -c 'echo "image: $(/usr/bin/python3.12 --version) | MLNODE_VLLM_MODULE in runner: $(grep -c MLNODE_VLLM_MODULE /app/packages/api/src/api/inference/vllm/runner.py) | $(/usr/bin/python3.12 -c "import vllm; print(\"vllm\", vllm.__version__)" 2>/dev/null | tail -1)"; echo "LDPATH=$LD_LIBRARY_PATH"' > /tmp/img-info.txt 2>&1
cat /tmp/img-info.txt
LD=$(grep "^LDPATH=" /tmp/img-info.txt | cut -d= -f2-)
sudo docker rm -f mlnode-video >/dev/null 2>&1
sudo rm -rf /home/ubuntu/gv/store-node
sudo docker run -d --name mlnode-video --gpus all --network host --shm-size 16g \
  -v /home/ubuntu/gv:/home/ubuntu/gv -v /mnt/ram:/mnt/ram \
  -e MLNODE_VLLM_MODULE=gonka_video.serve -e VLLM_PYTHON_PATH=/home/ubuntu/gv/venv-omni/bin/python \
  -e MLNODE_HANG_GRACE_SEC=0 \
  -e LD_LIBRARY_PATH=/home/ubuntu/gv/venv-omni/lib/python3.12/site-packages/nvidia/cu13/lib:$LD \
  -e GONKA_VIDEO_STORE=/home/ubuntu/gv/store-node -e GONKA_VIDEO_THRESHOLDS=/home/ubuntu/gv/results/e2e/thresholds_xhw.json \
  -e GONKA_VIDEO_SECRET=5eed5eed5eed5eed -e HF_HOME=/home/ubuntu/gv/hf \
  $IMG python -m uvicorn api.app:app --host 0.0.0.0 --port 8080 >/dev/null
for i in $(seq 1 60); do curl -s -m 3 -o /dev/null localhost:8080/api/v1/state && break; sleep 3; done
if curl -s -m 3 -o /dev/null localhost:8080/api/v1/state; then
  echo "MLNODE-UP $(date -u +%T)"
  HF_HOME=/home/ubuntu/gv/hf venv/bin/python -u work/test-mlnode.py http://127.0.0.1:8080 results/mlnode-test.json 2>&1 | grep --line-buffered -v -E "it/s\]|Loading|Warning|deprecate\("
else
  echo "MLNODE-FAILED"; sudo docker logs --tail 30 mlnode-video 2>&1 | cut -c1-240
fi
sudo docker logs mlnode-video > logs/mlnode-container.log 2>&1
echo "MLNODE-TEST-END $(date -u +%T)"
