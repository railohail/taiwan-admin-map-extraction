"""Run eval_real_figures.py for one checkpoint without touching the original
real_figures/pred or real_figures_*.csv/json: everything is written under
<this folder>/<tag>/.

    conda activate plus
    python real_figures_township_combos_eval/run_eval.py <tag> <checkpoint.pth>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
V3 = os.path.dirname(HERE)
tag, checkpoint = sys.argv[1], sys.argv[2]
out = os.path.join(HERE, tag)
root = os.path.join(out, "real_figures")
os.makedirs(root, exist_ok=True)
for name in ("images", "gt", "manifest.json"):
    link = os.path.join(root, name)
    if not os.path.lexists(link):
        os.symlink(os.path.join(V3, "real_figures", name), link)
link = os.path.join(out, "rule_based_summary.json")
if not os.path.lexists(link):
    os.symlink(os.path.join(V3, "rule_based_summary.json"), link)

sys.path.insert(0, V3)
import eval_real_figures as erf

erf.V3_DIR = out            # redirects the CSV / JSON outputs
sys.argv = ["eval_real_figures.py", "--root", root, "--checkpoint", checkpoint]
erf.main()
