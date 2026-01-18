#!/bin/bash

# Script to fine-tune Generative Retrieval (T5-small) model on OpenI dataset
# Single GPU setup for OpenI fine-tuning

# Activate conda environment
source /home/ec2-user/miniconda3/etc/profile.d/conda.sh
conda activate genius2

# Path to the codebase and config file
genir_dir="/home/ec2-user/genius/GENIUS-CVPR25"
SRC="$genir_dir/src"

# Path to common dir
COMMON_DIR="$SRC/common"

# Path to MBEIR data
MBEIR_DATA_DIR="$genir_dir/M-BEIR"

# Path to config dir
MODEL="generative_retriever"
MODEL_DIR="$SRC/models/$MODEL"
SIZE="large"
MODE="train"
EXP_NAME="inbatch"
CONFIG_DIR="$MODEL_DIR/configs_scripts/$SIZE/$MODE/$EXP_NAME"

# Set CUDA devices and PYTHONPATH - Single GPU setup
export CUDA_VISIBLE_DEVICES=0
NPROC=1
export PYTHONPATH=$SRC
echo "PYTHONPATH: $PYTHONPATH"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# Update config - using OpenI config
CONFIG_PATH="$CONFIG_DIR/inbatch_openi.yaml"
cd $COMMON_DIR
python3 config_updater.py \
    --update_mbeir_yaml_instruct_status \
    --mbeir_yaml_file_path $CONFIG_PATH \
    --enable_instruct True

# Change to model directory
cd $MODEL_DIR
SCRIPT_NAME="train.py"
echo "CONFIG_PATH: $CONFIG_PATH"
echo "SCRIPT_NAME: $SCRIPT_NAME"

export TOKENIZERS_PARALLELISM=false

# Run training command - Single GPU, no distributed
# For single GPU, we run without torch.distributed.run
python3 $MODEL_DIR/$SCRIPT_NAME \
    --config_path "$CONFIG_PATH" \
    --genir_dir "$genir_dir" \
    --mbeir_data_dir "$MBEIR_DATA_DIR"
