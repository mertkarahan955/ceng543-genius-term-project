# OpenI GENIUS Experiment Log

## Experiment Information

- **Experiment Name**: OpenI Chest X-ray Retrieval with GENIUS
- **Date Started**: 2026-01-18
- **Dataset**: OpenI (Indiana University Chest X-ray Collection)
- **Task**: Image-to-Text Retrieval (Chest X-ray → Radiology Report)
- **Training Strategy**: Standalone fine-tuning from pre-trained GENIUS checkpoints
- **MBEIR Task ID**: task3 (image → text)
- **Dataset ID**: 11

---

## Dataset Statistics

### Raw Dataset
- **Source Location**: `/home/ec2-user/genius/GENIUS-CVPR25/dataset/versions/2/`
- **Reports CSV**: `indiana_reports.csv`
- **Images Directory**: `images/images_normalized/`
- **Raw Images**: 7,470 DICOM PNG files
- **Unique Reports**: 3,851 patients with reports

### Processed Dataset (MBEIR Format)

#### Images
- **Processed Images**: 7,470 JPG files
- **Output Location**: `M-BEIR/mbeir_images/openi_images/`
- **Processing**: Resized (shortest side=256px) + JPG conversion
- **Corrupted/Invalid**: 0 files

#### Candidate Pool
- **Location**: `M-BEIR/cand_pool/local/mbeir_openi_task3_cand_pool.jsonl`
- **Total Candidates**: 3,056 unique radiology reports
- **Modality**: text only
- **Avg Report Length**: ~40 words
- **Deduplication**: Applied (reports with identical findings+impression merged)

#### Queries
- **Total Queries**: 7,430 (some patients have multiple X-ray views)
- **UIDs with Images**: 3,851
- **Query Modality**: image only

**Data Split** (70/15/15):
| Split | Queries | Location |
|-------|---------|----------|
| Train | 5,201 | `M-BEIR/query/train/mbeir_openi_task3_train.jsonl` |
| Validation | 1,114 | `M-BEIR/query/val/mbeir_openi_task3_val.jsonl` |
| Test | 1,115 | `M-BEIR/query/test/mbeir_openi_task3_test.jsonl` |

**Statistics per Split**:
- **Train Set**:
  - Queries: 5,201
  - Unique Documents Referenced: 2,747 reports
  - Avg Positive Candidates per Query: 1.0

- **Validation Set**:
  - Queries: 1,114
  - Unique Documents Referenced: 895 reports
  - Avg Positive Candidates per Query: 1.0

- **Test Set**:
  - Queries: 1,115
  - Unique Documents Referenced: 906 reports
  - Avg Positive Candidates per Query: 1.0

---

## Preprocessing Steps

### Phase 1: Image Processing ✅
- **Status**: Completed
- **Command**:
  ```bash
  python openi_data_preprocessor.py \
      --mbeir_data_dir /home/ec2-user/genius/GENIUS-CVPR25/M-BEIR \
      --enable_image_processing
  ```
- **Duration**: ~5 minutes
- **Success Metrics**:
  - ✅ All 7,470 images processed successfully
  - ✅ 0 corrupted files
  - ✅ All images converted to JPG format
  - ✅ All images resized (shortest dimension = 256px)

### Phase 2: Candidate Pool Generation ✅
- **Status**: Completed
- **Command**:
  ```bash
  python openi_data_preprocessor.py \
      --mbeir_data_dir /home/ec2-user/genius/GENIUS-CVPR25/M-BEIR \
      --enable_candidate_pool
  ```
- **Success Metrics**:
  - ✅ 3,056 unique reports in candidate pool
  - ✅ 0 duplicate entries
  - ✅ All reports have proper MBEIR format
  - ✅ `src_content` field properly populated

### Phase 3: MBEIR Conversion ✅
- **Status**: Completed
- **Command**:
  ```bash
  python openi_data_preprocessor.py \
      --mbeir_data_dir /home/ec2-user/genius/GENIUS-CVPR25/M-BEIR \
      --enable_mbeir_conversion
  ```
- **Success Metrics**:
  - ✅ 7,430 query entries created
  - ✅ Train/Val/Test split: 5,201 / 1,114 / 1,115
  - ✅ All queries have valid `pos_cand_list`
  - ✅ Image paths are relative and valid
  - ✅ Query instructions TSV created

---

## GENIUS Pipeline Stages

### Stage 0: Feature Extraction with CLIP-SF

#### Pre-trained Model Download ✅
- **Model**: CLIP-SF (Score Fusion) ViT-L/14
- **Source**: [UniIR HuggingFace](https://huggingface.co/TIGER-Lab/UniIR)
- **Checkpoint Path**: `checkpoint/CLIP_SF/clip_sf_large.pth`
- **Size**: 4.8 GB
- **Status**: Downloaded

#### Candidate Pool Feature Extraction 🔄
- **Status**: In Progress
- **Config**: `src/feature_extraction/config_cand.yaml`
- **Command**:
  ```bash
  export PYTHONPATH=/home/ec2-user/genius/GENIUS-CVPR25/src:$PYTHONPATH
  cd src/feature_extraction
  python clip_feature_extraction_cand.py \
      --mbeir_data_dir /home/ec2-user/genius/GENIUS-CVPR25/M-BEIR \
      --config_path config_cand.yaml
  ```
- **Expected Output**: `extracted_embed/CLIP_SF/cand/cand_mbeir_openi_task3_IT_dict.pt`
- **Embedding Dimensions**:
  - Text embeddings: [3,056, 768]
  - Image embeddings: N/A (candidate pool is text-only)

#### Training Query Feature Extraction ⏳
- **Status**: Pending
- **Config**: `src/feature_extraction/config_train_openi.yaml`
- **Command**:
  ```bash
  export PYTHONPATH=/home/ec2-user/genius/GENIUS-CVPR25/src:$PYTHONPATH
  cd src/feature_extraction
  python clip_feature_extration_train.py \
      --mbeir_data_dir /home/ec2-user/genius/GENIUS-CVPR25/M-BEIR \
      --config_path config_train_openi.yaml
  ```
- **Expected Output**:
  - `extracted_embed/CLIP_SF/train_openi/query_SFpretrained_instruction_IT_dict.pt`
  - `extracted_embed/CLIP_SF/train_openi/pool_SFpretrained_IT_dict.pt`

### Stage 1: Residual Quantization ⏳
- **Status**: Not Started
- **Pre-trained Model**: `checkpoint/rq_clip_large.pth`
- **Strategy**: Fine-tune from pre-trained checkpoint
- **Config Path**: `src/models/residual_quantization/configs_scripts/large/train/inbatch/inbatch.yaml`
- **Training Plan**:
  - Load pre-trained RQ checkpoint
  - Fine-tune on OpenI CLIP embeddings
  - Lower learning rate (e.g., 1e-5 instead of 1e-4)
  - Monitor quantization loss

### Stage 2: Generator (T5-small) Training ⏳
- **Status**: Not Started
- **Pre-trained Model**: `checkpoint/GENIUS_t5small.pth`
- **Strategy**: Fine-tune from pre-trained checkpoint
- **Config Path**: `src/models/generative_retriever/configs_scripts/large/train/inbatch/inbatch.yaml`
- **Training Plan**:
  - Load pre-trained T5 generator
  - Use fine-tuned RQ model from Stage 1
  - Fine-tune on OpenI training queries
  - Monitor generation loss and beam search quality

### Stage 3: Inference & Evaluation ⏳
- **Status**: Not Started
- **Evaluation Splits**: Validation + Test
- **Trie Implementation**: C++ (compile with pybind11)

---

## Evaluation Metrics (To Be Computed)

### Primary Metrics
- **Recall@1**: Percentage of queries where correct report is in top-1 prediction
- **Recall@5**: Percentage of queries where correct report is in top-5 predictions
- **Recall@10**: Percentage of queries where correct report is in top-10 predictions
- **Mean Reciprocal Rank (MRR)**: Average of 1/rank for first correct prediction

### Baseline Comparisons
- **CLIP-SF (Direct Embedding)**: Nearest neighbor search on CLIP embeddings
- **GENIUS (Original)**: Pre-trained model without fine-tuning
- **GENIUS (Fine-tuned)**: Our fine-tuned model

### Target Performance
- Goal: Achieve competitive performance with embedding-based methods
- Biomedical Domain Challenge: Expect domain shift from natural images
- Success Threshold: Recall@10 > 30% (given domain gap)

---

## Experimental Configuration

### Hardware
- **GPU**: (To be determined from environment)
- **RAM**: (To be determined)
- **Storage**: Local NVMe/SSD

### Software Environment
- **Conda Environment**: genius2
- **Python**: 3.10
- **PyTorch**: (Version from environment)
- **Key Dependencies**: transformers, torchvision, PIL, pandas

### Hyperparameters

#### Feature Extraction
- **Batch Size**: 2 (candidate pool), 2048 (queries)
- **Image Size**: 224×224
- **Workers**: 16
- **FP16**: Enabled

#### Residual Quantization (Planned)
- **Learning Rate**: TBD (lower than original, e.g., 1e-5)
- **Num Levels**: 8
- **Codebook Size**: 4096 per level
- **Batch Size**: TBD
- **Epochs**: TBD

#### Generator Training (Planned)
- **Model**: T5-small
- **Learning Rate**: TBD
- **Batch Size**: TBD
- **Beam Width**: TBD
- **Epochs**: TBD

---

## Results Log

### Validation Set Results
| Model | Recall@1 | Recall@5 | Recall@10 | MRR | Notes |
|-------|----------|----------|-----------|-----|-------|
| CLIP-SF Baseline | TBD | TBD | TBD | TBD | Direct embedding search |
| GENIUS (Original) | TBD | TBD | TBD | TBD | Pre-trained, no fine-tuning |
| GENIUS (Fine-tuned) | TBD | TBD | TBD | TBD | Our fine-tuned model |

### Test Set Results
| Model | Recall@1 | Recall@5 | Recall@10 | MRR | Notes |
|-------|----------|----------|-----------|-----|-------|
| CLIP-SF Baseline | TBD | TBD | TBD | TBD | Direct embedding search |
| GENIUS (Original) | TBD | TBD | TBD | TBD | Pre-trained, no fine-tuning |
| GENIUS (Fine-tuned) | TBD | TBD | TBD | TBD | Our fine-tuned model |

---

## Observations & Notes

### Data Quality
- Reports contain both FINDINGS and IMPRESSION sections
- Some fields anonymized with "XXXX" markers
- Report quality appears good with medical terminology

### Challenges
1. **Domain Shift**: GENIUS trained on natural images, OpenI is biomedical
2. **Limited Training Data**: Only ~5K training queries vs. original GENIUS training
3. **Vocabulary Gap**: Medical terminology vs. natural language captions

### Next Steps
- [ ] Complete candidate pool feature extraction
- [ ] Run training query feature extraction
- [ ] Download RQ and Generator checkpoints
- [ ] Fine-tune residual quantization
- [ ] Fine-tune generator
- [ ] Run evaluation on validation set
- [ ] Run evaluation on test set
- [ ] Compare with CLIP-SF baseline
- [ ] Document all metrics and observations

---

## Code & Configuration Files

### Modified/Created Files
1. `src/data/preprocessing/openi_data_preprocessor.py` - Complete rewrite for MBEIR compliance
2. `src/feature_extraction/config_cand.yaml` - Updated for OpenI standalone
3. `src/feature_extraction/config_train_openi.yaml` - New config for OpenI training
4. `M-BEIR/instructions/query_instructions.tsv` - OpenI task instructions

### Key Directories
- **Data**: `/home/ec2-user/genius/GENIUS-CVPR25/M-BEIR/`
- **Checkpoints**: `/home/ec2-user/genius/GENIUS-CVPR25/checkpoint/`
- **Embeddings**: `/home/ec2-user/genius/GENIUS-CVPR25/extracted_embed/`
- **Logs**: `/home/ec2-user/genius/GENIUS-CVPR25/experiments/`

---

**Last Updated**: 2026-01-18 11:30 UTC
**Status**: Feature Extraction Stage 0 in progress
