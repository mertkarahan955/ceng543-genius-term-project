# Feature Extraction CLIP model on MBEIR dataset

# Path to the codebase and config file
genir_dir="/home/ec2-user/genius/GENIUS-CVPR25"
SRC="$genir_dir/src"

# Path to common dir
COMMON_DIR="$SRC/common"

# Path to MBEIR data and GENIUS directory where we store the checkpoints, embeddings, etc.
MBEIR_DATA_DIR="$genir_dir/M-BEIR"

# Path to config dir
MODEL="clip_sf"
MODEL_DIR="$SRC/feature_extraction"
CONFIG_DIR="$MODEL_DIR"

# Set CUDA devices and PYTHONPATH (single GPU setup)
export CUDA_VISIBLE_DEVICES=0
NPROC=1
export PYTHONPATH=$SRC
echo "PYTHONPATH: $PYTHONPATH"
echo "CUDA_VISIBLE_DEVICES: $CUDA_VISIBLE_DEVICES"

# Update config
CONFIG_PATH="$CONFIG_DIR/config_cand.yaml"
cd $COMMON_DIR
python config_updater.py \
    --update_mbeir_yaml_instruct_status \
    --mbeir_yaml_file_path $CONFIG_PATH \
    --enable_instruct True

# Change to model directory
cd $MODEL_DIR
SCRIPT_NAME="clip_feature_extraction_cand.py"
echo "CONFIG_PATH: $CONFIG_PATH"
echo "SCRIPT_NAME: $SCRIPT_NAME"

# Run training command
python3 -m torch.distributed.run --nproc_per_node=$NPROC $MODEL_DIR/$SCRIPT_NAME \
    --config_path "$CONFIG_PATH" \
    --genir_dir "$genir_dir" \
    --mbeir_data_dir "$MBEIR_DATA_DIR"