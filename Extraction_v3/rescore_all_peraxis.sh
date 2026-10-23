#!/bin/bash
# Re-score every VLM-only baseline with the per-axis coordinate decoding fix.
# NO API CALLS - reads the saved raw responses only. Safe to re-run.
set -u
P=/home/railohail/miniconda3/envs/plus/bin/python
export PYTHONPATH=/home/railohail/VLM_Extraction_Example
cd /home/railohail/VLM_Extraction_Example/Extraction_v3

run () {  # $1=level $2=raw_dir $3=tag
  echo "=== $3 $1 ==="
  $P rescore_claude.py --level "$1" --limit 100 --raw_dir "$2" \
     --out_csv "${3}_${1}_per_image_peraxis.csv" \
     --out_json "${3}_${1}_summary_peraxis.json" 2>&1 | tail -6
}
run county   gemini_only_raw      gemini
run county   gpt_only_raw         gpt
run county   claude_only_raw      opus48
run county   fable_only_raw       fable
run township gemini_township_raw  gemini
run township gpt_township_raw     gpt
run township claude_township_raw  opus48
run township fable_township_raw   fable
echo "ALL PER-AXIS RESCORES DONE"
