# !/usr/bin/sh
#export LD_LIBRARY_PATH=/opt/conda/envs/resshift/lib/python3.10/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH
#CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --standalone --nproc_per_node=8 --nnodes=1 main.py --cfg_path configs/mosaic.yaml --save_dir deblur1
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 torchrun --standalone --nproc_per_node=8 --nnodes=1 main.py --cfg_path configs/mosaic_tunedecoder.yaml --save_dir deblur4dc
