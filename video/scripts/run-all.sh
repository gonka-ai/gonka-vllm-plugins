#!/bin/bash
# run-all.sh: honest H200 records replayed on this GPU (sampling steps and PoC traces), then the
# full cycle with the videoval package.
export HF_HOME=/home/ubuntu/gv/hf
cd /home/ubuntu/gv/src
rm -f ../results/xhw_a100_infer.jsonl ../results/xhw_a100_poc.jsonl
../venv/bin/python -u xinfer.py validate ../results/x/infer_h200.pt ../results/xhw_a100_infer.jsonl
for c in noreflect ours; do
  ../venv/bin/python -u xpoc.py validate ../results/x/poc_h200_$c.pt ../results/xhw_a100_poc.jsonl
done
echo "XHW-DONE $(date -u +%T)"
cd /home/ubuntu/gv/work
rm -rf ../results/e2e
../venv/bin/python -u e2e.py ../results/e2e
echo "RUN-ALL-DONE $(date -u +%T)"
