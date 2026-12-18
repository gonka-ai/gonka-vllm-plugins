#!/bin/bash
# setup-a100.sh: Python env (same versions as the H200/B200 runs), Wan 2.1 1.3B, the FastWan
# step-distilled transformer, and the honest step records made on the H200 (urls.txt: "NAME<TAB>URL").
set -x
mkdir -p /home/ubuntu/gv/{models,logs,results/x,src,store}
sudo -n mkdir -p /mnt/local && sudo -n ln -sfn /home/ubuntu/gv /mnt/local/gv
cd /home/ubuntu/gv
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH=$HOME/.local/bin:$PATH HF_HOME=/home/ubuntu/gv/hf UV_HTTP_TIMEOUT=600
uv venv venv --python 3.12 -q
export VIRTUAL_ENV=/home/ubuntu/gv/venv
uv pip install -q torch==2.16.0 torchvision --torch-backend=auto
uv pip install -q diffusers==0.43.0 transformers==5.27.1 accelerate safetensors numpy scipy ftfy sentencepiece protobuf "huggingface_hub[cli]" pillow imageio imageio-ffmpeg pytest
venv/bin/python -c 'import torch, diffusers, transformers; print("env:", torch.__version__, torch.version.cuda, diffusers.__version__, transformers.__version__, torch.cuda.get_device_name(0))'
while IFS=$'\t' read -r name url; do
  curl -sS --fail -o "results/x/$name" "$url" && echo "S3-OK $name $(stat -c %s results/x/$name)"
done < urls.txt
rm -f urls.txt
HF=venv/bin/hf
$HF download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --revision 0fad780a534b6463e45facd96134c9f345acfa5b --local-dir models/wan21-1.3b > logs/dl-wan.log 2>&1 && echo DL-OK wan21-1.3b
$HF download FastVideo/FastWan2.1-T2V-1.3B-Diffusers --include "transformer/*" --local-dir models/fastwan-1.3b > logs/dl-fastwan.log 2>&1 && echo DL-OK fastwan-1.3b
du -sh models/*; df -h / | tail -1
echo "SETUP-DONE $(date -u +%T)"
