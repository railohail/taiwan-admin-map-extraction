#!/bin/bash
# Retries the (resumable) pipeline batch until no image is failed.
# Quota-dead attempts fail fast and cost nothing; loop caps at 15 tries (~30 h).
cd /home/railohail/VLM_Extraction_Example/Extraction_v3
for i in $(seq 1 15); do
  echo "=== attempt $i $(date) ==="
  /home/railohail/miniconda3/envs/plus/bin/python run_full_pipeline_batch.py --limit 98
  nf=$(/home/railohail/miniconda3/envs/plus/bin/python -c "import json; print(json.load(open('pipeline_batch_summary.json'))['config']['n_failed'])")
  echo "=== n_failed=$nf ==="
  [ "$nf" = "0" ] && echo "=== COMPLETE $(date) ===" && exit 0
  sleep 7200
done
echo "=== gave up after 15 attempts ==="
