#!/bin/bash
# setup.sh: Python env (torch, diffusers) and the Wan 2.1 1.3B checkpoints: original (pinned as in the C1
# report), the FastWan step-distilled transformer, and GGUF quantizations of the transformer.
set -x
cd /mnt/local/gv
export HF_HOME=/mnt/local/gv/hf UV_HTTP_TIMEOUT=600
uv venv /mnt/local/gv/venv --python 3.12 -q
export VIRTUAL_ENV=/mnt/local/gv/venv
uv pip install -q torch --torch-backend=auto
uv pip install -q "diffusers>=0.35" transformers accelerate safetensors gguf numpy scipy ftfy sentencepiece protobuf "huggingface_hub[cli]" imageio imageio-ffmpeg
/mnt/local/gv/venv/bin/python -c "import torch, diffusers, transformers; print(\"env:\", torch.__version__, torch.version.cuda, diffusers.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
HF=/mnt/local/gv/venv/bin/hf
$HF download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --revision 0fad780a534b6463e45facd96134c9f345acfa5b --local-dir models/wan21-1.3b > logs/dl-wan.log 2>&1 && echo DL-OK wan21-1.3b
$HF download FastVideo/FastWan2.1-T2V-1.3B-Diffusers --include "transformer/*" "model_index.json" "scheduler/*" "README.md" --local-dir models/fastwan-1.3b > logs/dl-fastwan.log 2>&1 && echo DL-OK fastwan-1.3b
$HF download samuelchristlie/Wan2.1-T2V-1.3B-GGUF --local-dir models/wan21-1.3b-gguf > logs/dl-gguf.log 2>&1 && echo DL-OK gguf
du -sh models/*; ls models/wan21-1.3b-gguf models/fastwan-1.3b
echo "SETUP-DONE $(date -u +%T)"
