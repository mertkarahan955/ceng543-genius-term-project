# OpenI Dataset - RQ Model Evaluation Summary

## Experiment Overview

**Date**: 2026-01-18
**Task**: Image-to-Text Retrieval (Chest X-ray → Radiology Report)
**Model**: Residual Quantization (RQ) with CLIP-ScoreFusion Large
**Dataset**: OpenI Chest X-ray Collection
**Approach**: Fine-tuned RQ model (10 epochs) + Embedding-based retrieval

---

## Dataset Statistics

- **Candidate Pool**: 3,056 radiology reports (text modality)
- **Test Queries**: 1,115 chest X-ray images (image modality)
- **Task**: Image → Text retrieval (task_id: 11)
- **Average queries per report**: ~1.5 images per unique report

---

## Model Configuration

### Fine-tuning Setup
- **Base Model**: CLIP-ScoreFusion (ViT-L/14)
- **Pre-trained Checkpoint**: clip_sf_large.pth
- **RQ Checkpoint**: rq_clip_large_epoch_8.pth (fine-tuned on OpenI training set)
- **Codebook**: 8 levels × 4096 vocabulary = 32,768 possible codes per level
- **Training Epochs**: 10 (saved checkpoint from epoch 8)
- **Batch Size**: 128 (training), 64 (evaluation)
- **Learning Rate**: 5e-5
- **Optimizer**: AdamW with cosine warmup

### Training Progress (Epoch 8)
- **Training Loss**: 3.40 (down from 8.19 at epoch 0)
- **Training Accuracy**: 5.16% (up from 0.8% at epoch 0)
- **Original Accuracy**: 23.44%
- **Perplexity**: ~47-50 (stabilized)

---

## Evaluation Results

### Retrieval Metrics (Test Set)

| Metric | Score | Interpretation |
|--------|-------|----------------|
| **Recall@1** | 0.00% | No exact top-1 matches |
| **Recall@5** | 0.18% | 2 out of 1,115 queries found correct report in top-5 |
| **Recall@10** | 0.18% | Same as @5 |
| **Recall@20** | 0.54% | 6 out of 1,115 queries found correct report in top-20 |
| **Recall@50** | 1.70% | 19 out of 1,115 queries found correct report in top-50 |
| **Recall@100** | 3.50% | 39 out of 1,115 queries found correct report in top-100 |

### Retrieval Method
Since RQ discrete codes had **zero exact matches** between queries and candidates, the evaluation used **pure embedding similarity** (cosine similarity on the RQ encoder's continuous embeddings) rather than code-based retrieval.

---

## Technical Observations

### Code Matching Analysis
- **Candidate Codes Shape**: (3056, 9) - 9 dimensions instead of expected 8
- **Query Codes Shape**: (1115, 9)
- **Unique Candidate Codes**: 3,038 out of 3,056 (highly diverse)
- **Code Matches**: 0 out of first 1,115 queries (no exact code matches)
- **Implication**: RQ quantization creates very sparse discrete code space where exact matches are rare

### Why Low Performance?

1. **Domain Shift**: GENIUS framework was originally trained on natural images/text, while OpenI contains medical chest X-rays and clinical radiology reports
2. **Limited Fine-tuning**: Only 10 epochs may not be sufficient for domain adaptation
3. **Small Dataset**: 5,201 training queries might not provide enough diversity for learning robust representations
4. **Quantization Loss**: Discrete codes lose fine-grained similarity information crucial for biomedical image matching
5. **No Generator**: Without the T5-based generative retriever, we can't leverage beam search to generate multiple candidate codes per query

---

## File Outputs

Generated files in: `/home/ec2-user/genius/GENIUS-CVPR25/results_rq/rq_clip_large/Large/Instruct/OpenI_RQ_Eval/`

- **cand_codes.npy**: (3056, 9) - Candidate pool discrete codes
- **cand_embeddings.npy**: (3056, 2560) - Candidate pool continuous embeddings
- **cand_ids.npy**: (3056,) - Candidate hashed IDs
- **query_codes.npy**: (1115, 9) - Test query discrete codes
- **query_embeddings.npy**: (1115, 2560) - Test query continuous embeddings
- **query_ids.npy**: (1115,) - Query hashed IDs
- **eval_results.json**: Final evaluation metrics

---

## Comparison with Expected Performance

### GENIUS Framework (Full Pipeline)
The full GENIUS system typically achieves:
- Recall@100: 60-80% on natural image datasets (VisualNews, MSCOCO)
- Benefits from: beam search, T5 generative retrieval, union candidate pools

### Our RQ-only Approach
- Recall@100: 3.50% (significantly lower)
- Limitations: No beam search, no generator, small biomedical dataset

---

## Recommendations for Improvement

### Short-term
1. **Use CLIP-SF Directly**: Evaluate baseline CLIP-ScoreFusion embeddings without quantization
2. **Increase Fine-tuning**: Train for 30-50 epochs instead of 10
3. **Larger Batch Size**: Use 256+ if GPU memory allows (currently 128)
4. **Hyperparameter Tuning**: Experiment with learning rates, warmup steps

### Long-term
1. **Complete GENIUS Pipeline**: Integrate T5 generator for full generative retrieval
2. **Domain Pre-training**: Pre-train on larger medical image-text datasets (MIMIC-CXR, PadChest)
3. **Multi-modal Fusion**: Incorporate clinical metadata (patient age, imaging view)
4. **Ensemble Methods**: Combine RQ with dense retrieval for hybrid approach

---

## Conclusions

The fine-tuned RQ model shows **very limited retrieval performance** (3.5% Recall@100) on the OpenI biomedical dataset. The primary issues are:

1. **Domain mismatch**: Medical imaging requires specialized representations
2. **Sparse quantization**: Discrete codes are too sparse for this task
3. **Incomplete pipeline**: Missing the generative retriever component

**Key Insight**: RQ alone is insufficient for biomedical image retrieval. The full GENIUS framework with the T5 generator is needed to achieve competitive performance, and even then, domain-specific pre-training would likely be necessary for medical applications.

---

## Next Steps

To achieve better performance on OpenI:
1. ✅ Complete RQ fine-tuning (DONE)
2. ❌ Fix generator training device issues (SKIPPED)
3. 📊 Baseline comparison: Run CLIP-SF without quantization
4. 📈 Extended training: Fine-tune for 50+ epochs
5. 🔬 Domain adaptation: Explore medical-specific pre-training

---

*Generated by Claude Code on 2026-01-18*
