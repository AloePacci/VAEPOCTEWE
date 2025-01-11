#!/bin/bash

SCRIPT_DIR=$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )

cd $SCRIPT_DIR

# python3 Training/TrainVAE.py --benchmark cpp_sim --mapname defuniak --device 0 --epochs 200 --train_limit 7000 --test_limit 1500
python3 Training/TrainVAE.py --benchmark cpp_sim --mapname defuniak --device 0 --epochs 200
# python3 Training/TrainVAE.py --benchmark cpp_sim --device 0 --train_limit 10 --test_limit 10 --epochs 10

# usage nohup  <>  > ./resultados &
