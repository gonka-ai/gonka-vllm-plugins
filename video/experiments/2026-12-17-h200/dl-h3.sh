#!/bin/bash
# dl-h3.sh: the Diffusers-format MiniMax H3 components (one copy of each), for the later check.
export HF_HOME=/mnt/local/gv/hf
cd /mnt/local/gv
for i in 1 2 3 4 5; do
  venv/bin/hf download MiniMaxAI/MiniMax-H3 --include "transformer/*" --include "vae/*" --include "audio_vae/*" --include "text_encoder/*" --include "tokenizer/*" --include "processor/*" --include "scheduler/*" --include "model_index.json" --local-dir models/minimax-h3 --max-workers 16 && { echo "DL-OK $(date -u +%T)"; break; }
  sleep 10
done
du -sh models/minimax-h3; echo "DL-DONE $(date -u +%T)"
