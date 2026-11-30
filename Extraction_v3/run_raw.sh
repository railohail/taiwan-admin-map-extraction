set -e
cd /home/railohail/VLM_Extraction_Example/Extraction_v3
echo "== 1 detector on originals"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_raw CUDA_VISIBLE_DEVICES=2 /home/railohail/miniconda3/envs/plus/bin/python georef_hint_detector.py
echo "== 2 names on originals"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_raw PIPE_VLM=opus55 /home/railohail/miniconda3/envs/plus/bin/python georef_name_counties.py; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_raw PIPE_VLM=astra /home/railohail/miniconda3/envs/plus/bin/python georef_name_counties.py
echo "== 3 originals, rotation search"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_raw GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --workers 16; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_raw GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_shape_match.py --tag _astra --workers 16
echo "== 4 originals v2 candidates"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_raw GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_hint_pipeline.py candidates --v2
echo "== 5 originals v2 choice"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_raw PIPE_VLM=opus55 /home/railohail/miniconda3/envs/plus/bin/python georef_hint_choose.py --v2
echo "== 6 originals v2 score"; GEOREF_ROOT=/home/railohail/VLM_Extraction_Example/Extraction_v3/real_figures_raw GEOREF_SEARCH=rt /home/railohail/miniconda3/envs/gis/bin/python georef_hint_pipeline.py score --v2 --tag _opus55
echo RAW DONE
