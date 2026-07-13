#!/bin/bash
source /data/fjh/anaconda3/etc/profile.d/conda.sh
conda activate vtscn-org

export OMP_NUM_THREADS=1
export gpu_num=1
export CUDA_VISIBLE_DEVICES="5"

exp_name="motif-predcls-eval"

archive_dir="/data/Code/SHAGCL-for-SGG/checkpoints/MotifsLike_GCL_Align_2025-12-10-19-15-38"

torchrun --nproc_per_node=$gpu_num --master_port=10029 \
    tools/relation_test_net.py \
    --config-file "$archive_dir/config.yml" \
    MODEL.WEIGHT "$archive_dir/model_0030000.pth" \
    DATASETS.VG_TEST "('VG_stanford_filtered_with_attribute_test', )" \
    TEST.IMS_PER_BATCH $gpu_num
    # MODEL.ROI_RELATION_HEAD.EVALUATE_REL_PROPOSAL False \
    # EXPERIMENT_NAME "$exp_name"
