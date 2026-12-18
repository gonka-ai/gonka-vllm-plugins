#!/bin/bash
# run-poc.sh: the PoC experiment for the three fingerprint configurations, 96 nonces per case.
cd /mnt/local/gv/src; export HF_HOME=/mnt/local/gv/hf
for cfg in ours-noreflect ours c1; do
  rm -f ../results/poc_$cfg.jsonl
  ../venv/bin/python poc.py --cfg $cfg --n 96 --out ../results/poc_$cfg.jsonl 2>&1 | grep -E "^cfg|^[a-z_0-9]+ +(n=|skipped)|POC-DONE|Error|Traceback|unavailable"
done
echo "RUN-POC-DONE $(date -u +%T)"
