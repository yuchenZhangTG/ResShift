#!/usr/bin/bash
# CUDA_VISIBLE_DEVICES=0 torchrun --standalone --nproc_per_node=1 --nnodes=1 main.py --cfg_path configs/mosaic.yaml --save_dir log2
python inference_resshift.py -i mosaic/val/images/ -o results --task mosaic \
 --chop_size 512 --chop_stride 512 --bs 2 --scale 1 
