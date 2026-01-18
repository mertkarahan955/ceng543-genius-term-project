#!/usr/bin/env python3
"""
Create qrels file from MBEIR query JSONL files.
QRels format: query_id 0 doc_id relevance_score task_id
"""

import argparse
import json
import os


def create_qrels_from_jsonl(query_jsonl_path, output_qrels_path):
    """
    Create a qrels file from a query JSONL file.

    Args:
        query_jsonl_path: Path to query JSONL file
        output_qrels_path: Path to output qrels file
    """
    os.makedirs(os.path.dirname(output_qrels_path), exist_ok=True)

    qrels_entries = []
    query_count = 0

    with open(query_jsonl_path, 'r') as f:
        for line in f:
            entry = json.loads(line.strip())
            qid = entry['qid']

            # Extract task_id from qid (format: "dataset_id:query_num")
            task_id = qid.split(':')[0]

            # Get positive candidates
            pos_cand_list = entry.get('pos_cand_list', [])

            # Create qrels entries for each positive candidate
            for did in pos_cand_list:
                # Format: query_id Q0 doc_id relevance_score task_id
                qrels_entries.append(f"{qid} 0 {did} 1 {task_id}\n")

            query_count += 1

    # Write qrels file
    with open(output_qrels_path, 'w') as f:
        f.writelines(qrels_entries)

    print(f"Created qrels file: {output_qrels_path}")
    print(f"  Queries: {query_count}")
    print(f"  QRels entries: {len(qrels_entries)}")


def main():
    parser = argparse.ArgumentParser(description='Create qrels file from MBEIR query JSONL')
    parser.add_argument('--query_jsonl', type=str, required=True,
                       help='Path to query JSONL file')
    parser.add_argument('--output_qrels', type=str, required=True,
                       help='Path to output qrels file')

    args = parser.parse_args()

    create_qrels_from_jsonl(args.query_jsonl, args.output_qrels)


if __name__ == '__main__':
    main()
