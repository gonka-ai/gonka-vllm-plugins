#!/bin/bash
# install-docker.sh: Docker and the NVIDIA container toolkit on the A100 node, then a GPU smoke test.
set -x
cd /home/ubuntu/gv
[ -f omni-node.pid ] && kill $(cat omni-node.pid) 2>/dev/null
rm -rf store store-bench store-omni store-omni-b /tmp/omni-*.mp4 /tmp/omni-h-*.txt
command -v docker >/dev/null || curl -fsSL https://get.docker.com | sudo sh
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor --yes -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
  | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
  | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
sudo apt-get update -qq
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
sudo usermod -aG docker ubuntu
set +x
echo "versions: $(sudo docker --version) | $(nvidia-ctk --version | head -1)"
sudo docker run --rm --gpus all ubuntu:24.04 nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>&1 | tail -3
echo "GPU-SMOKE-EXIT $?"
df -h / | tail -1
echo "DOCKER-INSTALL-DONE $(date -u +%T)"
