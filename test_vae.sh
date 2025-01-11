#!/bin/bash

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

cd $SCRIPT_DIR

# python3 Training/testVAEUnet.py --benchmark cpp_sim --device 0 --triangular true --kw_sim 0 --kc_sim 1.5 --gamma_sim 0.3 --flow_sim 20 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5
# python3 Training/testVAEUnet_continuous.py --benchmark cpp_sim --device 0 --triangular true --kw_sim 0 --kc_sim 1.5 --gamma_sim 0.3 --flow_sim 20 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5
# python3 Training/testVAEUnet_paper.py --benchmark cpp_sim --device 0 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --kw_sim 2.2 --kc_sim 3.1 --gamma_sim 0.6 --flow 15


# python3 Training/testVAEUnet_continuous.py --benchmark cpp_sim --device 0 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --kw_sim 2.2 --kc_sim 3.1 --gamma_sim 0.6 --flow 15 --destfoldindex 0
# python3 Training/testVAEUnet_continuous.py --benchmark cpp_sim --device 0 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --kw_sim 0 --kc_sim 0 --gamma_sim 0.3 --flow_sim 50 --destfoldindex 1
# python3 Training/testVAEUnet_continuous.py --benchmark cpp_sim --device 0 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --triangular true --kw_sim 0 --kc_sim 1.5 --gamma_sim 0.3 --flow_sim 20

#defuniak triangular
# python3 Training/testVAEUnet_continuous.py --benchmark cpp_sim --device 0 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --kw_sim 2.2 --kc_sim 3.1 --gamma_sim 0.6 --flow 15

python3 Training/testVAEUnet_double.py --benchmark cpp_sim --device 0 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --kw_sim 2.2 --kc_sim 3.1 --gamma_sim 0.6 --flow 15
# python3 Training/testVAEUnet_double.py --benchmark cpp_sim --device 0 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --kw_sim 0 --kc_sim 0 --gamma_sim 0.3 --flow_sim 50
# python3 Training/testVAEUnet_double.py --benchmark cpp_sim --device 0 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --triangular true --kw_sim 0 --kc_sim 1.5 --gamma_sim 0.3 --flow_sim 20

#radius 4
# python3 Training/testVAEUnet_continuous.py --benchmark cpp_sim --device 1 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --kw_sim 2.2 --kc_sim 3.1 --gamma_sim 0.6 --flow 15 --modelpath runs/article_VAE/radius4/dispersion/VAEUnet_cpp_sim_test.pth --influence_radius 4
# python3 Training/testVAEUnet_continuous.py --benchmark cpp_sim --device 1 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --kw_sim 0 --kc_sim 0 --gamma_sim 0.3 --flow_sim 50 --destfoldindex 1 --modelpath runs/article_VAE/radius4/generalized/VAEUnet_cpp_sim_test.pth --influence_radius 4
# python3 Training/testVAEUnet_continuous.py --benchmark cpp_sim --device 1 --model DynvaeUnet --mapmemory 5 --mapname defuniak --predictions_step 5 --to_svg false --triangular true --kw_sim 0 --kc_sim 1.5 --gamma_sim 0.3 --flow_sim 20 --destfoldindex 2 --modelpath runs/article_VAE/radius4/generalized/VAEUnet_cpp_sim_test.pth --influence_radius 4
