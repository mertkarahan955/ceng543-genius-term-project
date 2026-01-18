#!/bin/bash

# Extract features for OpenI test set
# Single GPU setup

# Activate conda environment
source /home/ec2-user/miniconda3/etc/profile.d/conda.sh
conda activate genius2

# Set paths
genir_dir="/home/ec2-user/genius/GENIUS-CVPR25"
SRC="$genir_dir/src"
COMMON_DIR="$SRC/common"
MBEIR_DATA_DIR="$genir_dir/M-BEIR"
MODEL_DIR="$SRC/feature_extraction"

# Set CUDA and PYTHONPATH
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$SRC

# Config paths
CONFIG_PATH="$MODEL_DIR/config_test_openi.yaml"

echo "Extracting test set features..."
echo "CONFIG_PATH: $CONFIG_PATH"

# Update config
cd $COMMON_DIR
python3 config_updater.py \
    --update_mbeir_yaml_instruct_status \
    --mbeir_yaml_file_path $CONFIG_PATH \
    --enable_instruct True

# Run feature extraction
cd $MODEL_DIR
python3 clip_feature_extration_train.py \
    --config_path "$CONFIG_PATH" \
    --genir_dir "$genir_dir" \
    --mbeir_data_dir "$MBEIR_DATA_DIR"
