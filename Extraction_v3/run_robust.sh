set -e
cd /home/railohail/VLM_Extraction_Example/Extraction_v3
echo "== 1 original set, rotation search"; GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --suffix _rt --workers 16
echo "== 2 detector on perturbed"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot CUDA_VISIBLE_DEVICES=2 /home/railohail/miniconda3/envs/plus/bin/python georef_hint_detector.py
echo "== 3 names on perturbed"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot PIPE_VLM=opus55 /home/railohail/miniconda3/envs/plus/bin/python georef_name_counties.py; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot PIPE_VLM=astra /home/railohail/miniconda3/envs/plus/bin/python georef_name_counties.py
echo "== 4 perturbed, scale+translation only"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --suffix _st --workers 16
echo "== 5 perturbed, rotation search"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --workers 16; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --tag _astra --workers 16
echo "== 6 perturbed v2 candidates"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_hint_pipeline.py candidates --v2
echo "== 7 perturbed v2 choice"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot PIPE_VLM=opus55 /home/railohail/miniconda3/envs/plus/bin/python georef_hint_choose.py --v2
echo "== 8 perturbed v2 score"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_rot GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_hint_pipeline.py score --v2 --tag _opus55
echo ROBUST DONE
