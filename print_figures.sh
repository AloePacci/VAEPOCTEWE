#!/bin/bash

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

cd $SCRIPT_DIR

# python3 FiguresAndScripts/print_figures.py --benchmark cpp_sim --kw_sim 0 --kc_sim 0 --gamma_sim 0.3 --device 0 --flow 50 --mapname defuniak --predictions_step 5
# python3 FiguresAndScripts/print_figures.py --benchmark cpp_sim --triangular true --kw_sim 0 --kc_sim 1.5 --gamma_sim 0.3 --flow_sim 20 --model DynvaeUnet --seed 8569  --device 0 --mapname defuniak --predictions_step 5
# python3 FiguresAndScripts/print_figures.py --benchmark cpp_sim --device 0 --kw_sim 2.2 --kc_sim 3.1 --gamma_sim 0.6 --flow 15 --mapname defuniak --predictions_step 5
python3 FiguresAndScripts/print_figures.py

# usage nohup  <>  > ./resultados &
