#!/bin/bash
# run-poc2.sh: once the first configuration has all its rows, stop the first runner and do the other
# two configurations with 48 nonces per case (the GPU is shared with the inference run).
cd /mnt/local/gv/src; export HF_HOME=/mnt/local/gv/hf
until [ "$(wc -l < ../results/poc_ours-noreflect.jsonl)" -ge 1536 ]; do sleep 15; done
sleep 20
kill -TERM -- -$(cat /mnt/local/gv/run-poc.pid) 2>/dev/null
sleep 5
for cfg in ours c1; do
  rm -f ../results/poc_$cfg.jsonl
  ../venv/bin/python -u poc.py --cfg $cfg --n 48 --out ../results/poc_$cfg.jsonl 2>&1 | grep --line-buffered -E "^cfg|^[a-z_0-9]+ +(n=|skipped)|POC-DONE|Error|Traceback|unavailable"
done
echo "RUN-POC2-DONE $(date -u +%T)"
