set -e
cd /home/railohail/VLM_Extraction_Example/Extraction_v3
echo "== 1 detector + rules"; CUDA_VISIBLE_DEVICES=1 /home/railohail/miniconda3/envs/plus/bin/python eval_real_figures.py
echo "== 2 composition"; python3 real_figures_composition.py
echo "== 3 full pipeline rescore"; /home/railohail/miniconda3/envs/plus/bin/python run_real_figures_pipeline.py --score_only
echo "== 4 Hu baseline rescore"; for a in "--arch resnet50" "--arch inception_v3" "--arch resnet50 --no_rotation"; do CUDA_VISIBLE_DEVICES=1 /home/railohail/miniconda3/envs/plus/bin/python hu_baseline_train.py $a --eval_only; done
echo "== 5 registration alignment"; /home/railohail/miniconda3/envs/gis/bin/python registration_alignment.py
echo "== 6 georef, registered figures"; for t in "" _astra _argon; do /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --tag "$t" --workers 16; done
GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --suffix _rt --workers 16
for t in _opus55 _astra; do /home/railohail/miniconda3/envs/gis/bin/python georef_hint_pipeline.py score --tag $t; /home/railohail/miniconda3/envs/gis/bin/python georef_hint_pipeline.py score --v2 --tag $t; done
for t in _opus55 _astra _argon; do /home/railohail/miniconda3/envs/gis/bin/python georef_hint_pipeline.py score --v3 --tag $t; done
echo "== 7 georef, perturbed"; /home/railohail/miniconda3/envs/gis/bin/python georef_perturb.py; R=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot
GEOREF_ROOT=$R /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --suffix _st --workers 16
GEOREF_ROOT=$R GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --workers 16; GEOREF_ROOT=$R GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --tag _astra --workers 16
GEOREF_ROOT=$R GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_hint_pipeline.py score --v2 --tag _opus55
echo "== 8 georef, originals"; /home/railohail/miniconda3/envs/gis/bin/python georef_raw.py; W=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_raw
GEOREF_ROOT=$W GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --workers 16; GEOREF_ROOT=$W GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --tag _astra --workers 16
GEOREF_ROOT=$W GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_hint_pipeline.py score --v2 --tag _opus55
echo RESCORE DONE
