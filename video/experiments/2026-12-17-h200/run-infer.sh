#!/bin/bash
# run-infer.sh: every step of 4 videos checked, for the honest executor and each cheaper variant.
cd /mnt/local/gv/src; export HF_HOME=/mnt/local/gv/hf
rm -f ../results/infer.jsonl
../venv/bin/python -u infer.py --out ../results/infer.jsonl --videos 4 --steps 50 --frames 33 2>&1 | grep --line-buffered -E "^latent|checks|INFER-DONE|Error|Traceback|unavailable"
echo "RUN-INFER-DONE $(date -u +%T)"
