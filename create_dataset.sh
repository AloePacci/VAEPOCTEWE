#!/bin/bash

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )
cd $SCRIPT_DIR

#acoruna
#python3 ModelTrain/dataset_creator.py --benchmark cpp_sim --model DynvaeUnet --mapmemory 5 --predictions_step 5 --set train --parallel true --N_episodes 5000
#python3 ModelTrain/dataset_creator.py --benchmark cpp_sim --model DynvaeUnet --mapmemory 5 --predictions_step 5 --set test --parallel true --N_episodes 1000
#python3 ModelTrain/dataset_creator.py --benchmark cpp_sim --model DynvaeUnet --mapmemory 5 --predictions_step 5 --set posttest --parallel true --N_episodes 50

#defuniak linear
# python3 ModelTrain/dataset_creator.py --benchmark cpp_sim --model DynvaeUnet --mapmemory 5 --kw_sim 2.2 --kc_sim 3.1 --gamma_sim 0.6 --flow 15 --predictions_step 5 --set train --mapname defuniak --parallel true --N_episodes 3000
# python3 ModelTrain/dataset_creator.py --benchmark cpp_sim --model DynvaeUnet --mapmemory 5 --kw_sim 2.2 --kc_sim 3.1 --gamma_sim 0.6 --flow 15 --predictions_step 5 --set test --mapname defuniak --parallel true --N_episodes 1000
# python3 ModelTrain/dataset_creator.py --benchmark cpp_sim --model DynvaeUnet --mapmemory 5 --kw_sim 2.2 --kc_sim 3.1 --gamma_sim 0.6 --flow 15 --predictions_step 5 --set posttest --mapname defuniak --parallel true --N_episodes 50

#defuniak dispersion
# python3 ModelTrain/dataset_creator.py --benchmark cpp_sim --kw_sim 0 --kc_sim 0 --gamma_sim 0.3 --flow_sim 50 --model DynvaeUnet --mapmemory 5 --predictions_step 5 --set train --mapname defuniak --parallel true --N_episodes 3000
# python3 ModelTrain/dataset_creator.py --benchmark cpp_sim --kw_sim 0 --kc_sim 0 --gamma_sim 0.3 --flow_sim 50 --model DynvaeUnet --mapmemory 5 --predictions_step 5 --set test --mapname defuniak --parallel true --N_episodes 1000
# python3 ModelTrain/dataset_creator.py --benchmark cpp_sim --kw_sim 0 --kc_sim 0 --gamma_sim 0.3 --flow_sim 50 --model DynvaeUnet --mapmemory 5 --predictions_step 5 --set posttest --mapname defuniak --parallel true --N_episodes 50

#defuniak triangular
# python3 ModelTrain/dataset_creator.py --triangular true --benchmark cpp_sim --kw_sim 0 --kc_sim 1.5 --gamma_sim 0.3 --flow_sim 20 --model DynvaeUnet --mapmemory 5 --predictions_step 5 --set train --mapname defuniak --parallel true --N_episodes 3000
# python3 ModelTrain/dataset_creator.py --triangular true --benchmark cpp_sim --kw_sim 0 --kc_sim 1.5 --gamma_sim 0.3 --flow_sim 20 --model DynvaeUnet --mapmemory 5 --predictions_step 5 --set test --mapname defuniak --parallel true --N_episodes 1000
# python3 ModelTrain/dataset_creator.py --triangular true --benchmark cpp_sim --kw_sim 0 --kc_sim 1.5 --gamma_sim 0.1 --flow_sim 20 --model DynvaeUnet --mapmemory 5 --predictions_step 5 --set posttest --mapname defuniak --parallel true --N_episodes 50

python3 ModelTrain/dataset.py --name dataset_cpp_sim_posttest_rrna_mem5_iter5_defuniak_influence4.npy
# python3 ModelTrain/dataset.py

# usage nohup  <>  > ./resultados &
