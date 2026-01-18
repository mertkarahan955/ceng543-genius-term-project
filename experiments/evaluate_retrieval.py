"""
Retrieval Evaluation Script for OpenI GENIUS Experiment

Calculates comprehensive retrieval metrics:
- Recall@K (K=1, 5, 10, 20, 50, 100)
- Mean Reciprocal Rank (MRR)
- Mean Average Precision (MAP)
- Normalized Discounted Cumulative Gain (NDCG@K)

Usage:
    python evaluate_retrieval.py \
        --predictions results/openi_predictions.jsonl \
        --ground_truth M-BEIR/query/test/mbeir_openi_task3_test.jsonl \
        --output results/openi_metrics.json
"""

import json
import argparse
from collections import defaultdict
from typing import List, Dict, Tuple
import numpy as np


def load_jsonl(file_path: str) -> List[Dict]:
    """Load JSONL file into list of dictionaries."""
    data = []
    with open(file_path, 'r') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def calculate_recall_at_k(predictions: Dict[str, List[str]],
                          ground_truth: Dict[str, List[str]],
                          k: int) -> float:
    """
    Calculate Recall@K.

    Args:
        predictions: {qid: [ranked list of predicted DIDs]}
        ground_truth: {qid: [list of relevant DIDs]}
        k: Top-k to consider

    Returns:
        Recall@K score (0-1)
    """
    recalls = []
    for qid, relevant_dids in ground_truth.items():
        if qid not in predictions:
            recalls.append(0.0)
            continue

        predicted_dids = predictions[qid][:k]

        # Count how many relevant docs are in top-k
        hits = len(set(predicted_dids) & set(relevant_dids))
        recall = hits / len(relevant_dids) if len(relevant_dids) > 0 else 0.0
        recalls.append(recall)

    return np.mean(recalls) if recalls else 0.0


def calculate_mrr(predictions: Dict[str, List[str]],
                  ground_truth: Dict[str, List[str]]) -> float:
    """
    Calculate Mean Reciprocal Rank.

    For each query, finds the rank of the first relevant document.
    MRR = average of 1/rank across all queries.
    """
    reciprocal_ranks = []

    for qid, relevant_dids in ground_truth.items():
        if qid not in predictions:
            reciprocal_ranks.append(0.0)
            continue

        predicted_dids = predictions[qid]

        # Find rank of first relevant document
        first_relevant_rank = None
        for rank, did in enumerate(predicted_dids, start=1):
            if did in relevant_dids:
                first_relevant_rank = rank
                break

        if first_relevant_rank:
            reciprocal_ranks.append(1.0 / first_relevant_rank)
        else:
            reciprocal_ranks.append(0.0)

    return np.mean(reciprocal_ranks) if reciprocal_ranks else 0.0


def calculate_map(predictions: Dict[str, List[str]],
                  ground_truth: Dict[str, List[str]]) -> float:
    """
    Calculate Mean Average Precision.

    For each query, calculates precision at each relevant document position,
    then averages across queries.
    """
    average_precisions = []

    for qid, relevant_dids in ground_truth.items():
        if qid not in predictions:
            average_precisions.append(0.0)
            continue

        predicted_dids = predictions[qid]
        relevant_set = set(relevant_dids)

        # Calculate precision at each rank where a relevant doc appears
        precisions = []
        num_relevant_found = 0

        for rank, did in enumerate(predicted_dids, start=1):
            if did in relevant_set:
                num_relevant_found += 1
                precision_at_rank = num_relevant_found / rank
                precisions.append(precision_at_rank)

        # Average precision for this query
        if precisions:
            avg_precision = np.mean(precisions)
        else:
            avg_precision = 0.0

        average_precisions.append(avg_precision)

    return np.mean(average_precisions) if average_precisions else 0.0


def calculate_ndcg_at_k(predictions: Dict[str, List[str]],
                        ground_truth: Dict[str, List[str]],
                        k: int) -> float:
    """
    Calculate Normalized Discounted Cumulative Gain at K.

    NDCG accounts for the position of relevant documents with logarithmic discount.
    """
    ndcg_scores = []

    for qid, relevant_dids in ground_truth.items():
        if qid not in predictions:
            ndcg_scores.append(0.0)
            continue

        predicted_dids = predictions[qid][:k]
        relevant_set = set(relevant_dids)

        # Calculate DCG (Discounted Cumulative Gain)
        dcg = 0.0
        for rank, did in enumerate(predicted_dids, start=1):
            if did in relevant_set:
                # Relevance score is 1 for relevant, 0 for non-relevant
                dcg += 1.0 / np.log2(rank + 1)

        # Calculate ideal DCG (all relevant docs at top positions)
        num_relevant = min(len(relevant_dids), k)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(num_relevant))

        # Normalized DCG
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcg_scores.append(ndcg)

    return np.mean(ndcg_scores) if ndcg_scores else 0.0


def evaluate_retrieval(predictions_file: str,
                      ground_truth_file: str,
                      output_file: str = None) -> Dict:
    """
    Run complete evaluation on retrieval results.

    Args:
        predictions_file: JSONL file with predictions
            Format: {"qid": "11:1", "predicted_dids": ["11:100", "11:200", ...]}
        ground_truth_file: MBEIR query file
            Format: {"qid": "11:1", "pos_cand_list": ["11:100"], ...}
        output_file: Optional path to save metrics JSON

    Returns:
        Dictionary of all computed metrics
    """
    # Load data
    print(f"Loading predictions from {predictions_file}...")
    predictions_data = load_jsonl(predictions_file)

    print(f"Loading ground truth from {ground_truth_file}...")
    ground_truth_data = load_jsonl(ground_truth_file)

    # Convert to dictionaries
    predictions = {item['qid']: item['predicted_dids'] for item in predictions_data}
    ground_truth = {item['qid']: item['pos_cand_list'] for item in ground_truth_data}

    print(f"\nEvaluating {len(ground_truth)} queries...")

    # Calculate all metrics
    metrics = {}

    # Recall@K for various K values
    k_values = [1, 5, 10, 20, 50, 100]
    print("\nCalculating Recall@K...")
    for k in k_values:
        recall = calculate_recall_at_k(predictions, ground_truth, k)
        metrics[f'recall@{k}'] = recall
        print(f"  Recall@{k}: {recall:.4f}")

    # MRR
    print("\nCalculating MRR...")
    mrr = calculate_mrr(predictions, ground_truth)
    metrics['mrr'] = mrr
    print(f"  MRR: {mrr:.4f}")

    # MAP
    print("\nCalculating MAP...")
    map_score = calculate_map(predictions, ground_truth)
    metrics['map'] = map_score
    print(f"  MAP: {map_score:.4f}")

    # NDCG@K
    print("\nCalculating NDCG@K...")
    for k in [5, 10, 20]:
        ndcg = calculate_ndcg_at_k(predictions, ground_truth, k)
        metrics[f'ndcg@{k}'] = ndcg
        print(f"  NDCG@{k}: {ndcg:.4f}")

    # Additional statistics
    metrics['num_queries'] = len(ground_truth)
    metrics['num_predictions'] = len(predictions)

    # Average number of relevant docs per query
    avg_relevant = np.mean([len(dids) for dids in ground_truth.values()])
    metrics['avg_relevant_per_query'] = avg_relevant

    # Save to file if specified
    if output_file:
        with open(output_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        print(f"\n✓ Metrics saved to {output_file}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate retrieval results")
    parser.add_argument('--predictions', type=str, required=True,
                       help='Path to predictions JSONL file')
    parser.add_argument('--ground_truth', type=str, required=True,
                       help='Path to ground truth MBEIR query file')
    parser.add_argument('--output', type=str, default=None,
                       help='Path to save metrics JSON (optional)')

    args = parser.parse_args()

    metrics = evaluate_retrieval(
        predictions_file=args.predictions,
        ground_truth_file=args.ground_truth,
        output_file=args.output
    )

    print("\n" + "="*80)
    print("EVALUATION COMPLETE")
    print("="*80)
    print(f"\nPrimary Metrics:")
    print(f"  Recall@1:  {metrics['recall@1']:.2%}")
    print(f"  Recall@5:  {metrics['recall@5']:.2%}")
    print(f"  Recall@10: {metrics['recall@10']:.2%}")
    print(f"  MRR:       {metrics['mrr']:.4f}")
    print(f"  MAP:       {metrics['map']:.4f}")


if __name__ == "__main__":
    main()
