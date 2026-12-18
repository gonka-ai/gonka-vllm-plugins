#!/bin/bash
# build-image.sh: build the video MLNode image on this node and run the MLNode test against it,
# with nothing from the host environment mounted except the model weights.
cd /home/ubuntu/gv
sudo docker rm -f mlnode-video >/dev/null 2>&1
rm -rf build && mkdir -p build/docker build/thresholds
cp -r work/videoval work/gonka_video work/pyproject.toml build/
find build -name __pycache__ -prune -exec rm -rf {} +
cp work/Dockerfile build/docker/Dockerfile
cp results/e2e/thresholds_xhw.json build/thresholds/wan2.1-t2v-1.3b.json
TAG=mlnode-video:4.0.0-sigma5-cu12-omni034-dev1
cd build && sudo DOCKER_BUILDKIT=1 docker build -q -t $TAG -f docker/Dockerfile . 2>&1 | tail -5
cd /home/ubuntu/gv
sudo docker image inspect $TAG --format 'BUILT {{.Id}} {{.Size}}' 2>&1 | awk '{printf "%s %s %.1f GB\n", $1, substr($2,1,19), $3/1e9}'
sudo docker builder prune -af >/dev/null 2>&1
df -h / | tail -1
sudo docker run -d --name mlnode-video --gpus all --network host --shm-size 16g \
  -v /mnt/ram:/mnt/ram -e GONKA_VIDEO_SECRET=5eed5eed5eed5eed \
  $TAG python -m uvicorn api.app:app --host 0.0.0.0 --port 8080 >/dev/null
for i in $(seq 1 60); do curl -s -m 3 -o /dev/null localhost:8080/api/v1/state && break; sleep 3; done
if curl -s -m 3 -o /dev/null localhost:8080/api/v1/state; then
  echo "MLNODE-UP $(date -u +%T)"
  GV_MODEL=/mnt/ram/wan21-1.3b HF_HOME=/home/ubuntu/gv/hf venv/bin/python -u work/test-mlnode.py http://127.0.0.1:8080 results/mlnode-image-test.json 2>&1 | grep --line-buffered -v -E "it/s\]|Loading|Warning|deprecate\("
else
  echo "MLNODE-FAILED"; sudo docker logs --tail 30 mlnode-video 2>&1 | cut -c1-240
fi
sudo docker logs mlnode-video > logs/mlnode-image-container.log 2>&1
echo "IMAGE-TEST-END $(date -u +%T)"
