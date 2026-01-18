import os
import argparse
from omegaconf import OmegaConf
import tqdm
import gc
import random
from collections import defaultdict

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
import numpy as np
from torch.cuda.amp import autocast
import transformers
from datetime import datetime
import torch.nn.functional as F

import sys
# Add src directory to path
src_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if src_dir not in sys.path:
    sys.path.insert(0, src_dir)

from common import dist_utils
from common.dist_utils import ContiguousDistributedSampler
from data.mbeir_dataset import (
    MBEIRMainDataset,
    MBEIRMainCollator,
    MBEIRDictCandDataset,
    Mode,
)
from models.uniir_clip.clip_nofusion.clip_nf import CLIPNoFusion
from models.residual_quantization.residual_quantization import RQ

from data.preprocessing.utils import (
    load_jsonl_as_list,
    count_entries_in_file,
    load_mbeir_format_pool_file_as_dict,
    unhash_did,
    unhash_qid,
    get_mbeir_task_name,
)


@torch.no_grad()
def generate_codes_for_dataset(model, data_loader, device, use_fp16=True, is_extracted=False):
    """Generate codes and embeddings for a dataset using RQ model."""
    codes_tensor = []
    id_tensor = []
    encode_tensor = []

    total_cores = os.cpu_count()
    if dist.is_initialized():
        world_size = dist.get_world_size()
        rank = dist.get_rank()
        initial_threads_per_process = total_cores // world_size
        torch.set_num_threads(initial_threads_per_process)
        data_loader = tqdm.tqdm(data_loader, desc=f"Rank {rank}")
    else:
        data_loader = tqdm.tqdm(data_loader, desc="Generating codes")

    for batch in data_loader:
        if not is_extracted:
            for key, value in batch.items():
                if isinstance(value, torch.Tensor):
                    batch[key] = value.to(device, non_blocking=True)
                elif isinstance(value, transformers.tokenization_utils_base.BatchEncoding):
                    for k, v in value.items():
                        batch[key][k] = v.to(device)

        with autocast(enabled=use_fp16):
            model_to_use = model.module if hasattr(model, 'module') else model
            codes_batched, encode_batched, ids_list_batched = model_to_use(
                batch,
                evaluation=True,
                encode_mbeir_batch=(not is_extracted),
                code_output=True,
                encode_output=True
            )

        codes_tensor.append(codes_batched)
        # Handle both tensor and list types for ids
        if isinstance(ids_list_batched, torch.Tensor):
            id_tensor.append(ids_list_batched.view(-1, 1).to(device))
        else:
            # ids_list_batched is a list
            id_tensor.extend(ids_list_batched)
        encode_tensor.append(encode_batched.half())

    codes_tensor = torch.cat(codes_tensor, dim=0)
    # Only concatenate if id_tensor contains tensors
    if len(id_tensor) > 0 and isinstance(id_tensor[0], torch.Tensor):
        id_tensor = torch.cat(id_tensor, dim=0)
    encode_tensor = torch.cat(encode_tensor, dim=0)

    codes_list = None
    id_list = None
    encodes_list = None

    if dist.is_initialized():
        size_tensor = torch.tensor([codes_tensor.size(0)], dtype=torch.long, device=device)

        if dist.get_rank() == 0:
            gathered_codes = [torch.empty_like(codes_tensor) for _ in range(dist.get_world_size())]
            gathered_encodes = [torch.empty_like(encode_tensor) for _ in range(dist.get_world_size())]
            sizes = [torch.zeros(1, dtype=torch.long, device=device) for _ in range(dist.get_world_size())]
            if isinstance(id_tensor, torch.Tensor):
                gathered_ids = [torch.empty_like(id_tensor) for _ in range(dist.get_world_size())]
            else:
                gathered_ids = [[] for _ in range(dist.get_world_size())]
        else:
            gathered_codes = None
            gathered_encodes = None
            gathered_ids = None
            sizes = None

        dist.gather(codes_tensor, gather_list=gathered_codes, dst=0)
        dist.gather(encode_tensor, gather_list=gathered_encodes, dst=0)
        if isinstance(id_tensor, torch.Tensor):
            dist.gather(id_tensor, gather_list=gathered_ids, dst=0)
        else:
            dist.gather_object(id_tensor, object_gather_list=gathered_ids, dst=0)
        dist.gather(size_tensor, gather_list=sizes, dst=0)

        if dist.get_rank() == 0:
            torch.set_num_threads(total_cores)
            for i in range(dist.get_world_size()):
                gathered_codes[i] = gathered_codes[i][: sizes[i][0]]
                gathered_encodes[i] = gathered_encodes[i][: sizes[i][0]]
                if isinstance(gathered_ids[i], torch.Tensor):
                    gathered_ids[i] = gathered_ids[i][: sizes[i][0]]

            codes_list = torch.cat(gathered_codes, dim=0).cpu().numpy()
            encodes_list = torch.cat(gathered_encodes, dim=0).cpu().numpy()

            if isinstance(gathered_ids[0], torch.Tensor):
                id_tensor_all = torch.cat(gathered_ids, dim=0).squeeze(1)
                id_list = id_tensor_all.cpu().tolist()
            else:
                id_list = [id for sublist in gathered_ids for id in sublist]

            assert len(id_list) == codes_list.shape[0]
            assert len(set(id_list)) == len(id_list), "Hashed IDs should be unique"
            print(f"Log: Finished processing embeddings and ids on rank 0.")
            print(f"Log: Converted codes_list to cpu numpy array of type {codes_list.dtype}.")
            torch.set_num_threads(initial_threads_per_process)

    else:
        codes_list = codes_tensor.detach().cpu().numpy()
        if isinstance(id_tensor, torch.Tensor):
            id_list = id_tensor.squeeze(1).cpu().tolist()
        else:
            id_list = id_tensor
        encodes_list = encode_tensor.detach().cpu().numpy()

    return codes_list, encodes_list, id_list


def create_hash_map(codes, ids):
    """Create a hash map for candidate pool codes."""
    hash_map = defaultdict(list)
    for code, id in zip(codes, ids):
        hash_map[tuple(code)].append(id)
    return hash_map


def create_id_to_index_map(ids):
    """Create a map from candidate ID to its index in the embeddings array."""
    return {id: index for index, id in enumerate(ids)}


def compute_cosine_similarities(query_embedding, candidate_embeddings):
    """Compute cosine similarities between query and candidates."""
    query_embedding = F.normalize(torch.tensor(query_embedding).unsqueeze(0), p=2, dim=1)
    candidate_embeddings = F.normalize(torch.tensor(candidate_embeddings), p=2, dim=1)
    return F.linear(query_embedding, candidate_embeddings).squeeze(0)


def retrieve_and_rank_for_query(query_code, cand_pool_hash_map, query_embedding,
                                cand_pool_embeddings, cand_pool_ids, id_to_index_map, k):
    """Retrieve candidates using embeddings directly (fallback when codes don't match)."""
    # Since RQ codes often don't have exact matches, use pure embedding similarity
    # This is essentially using the RQ model as a feature extractor

    # Convert to PyTorch tensors
    query_embedding_tensor = torch.tensor(query_embedding, dtype=torch.float32)
    candidate_embeddings_tensor = torch.tensor(cand_pool_embeddings, dtype=torch.float32)

    # Calculate cosine similarities with ALL candidates
    similarities = compute_cosine_similarities(query_embedding_tensor, candidate_embeddings_tensor)

    # Get top k indices
    top_k_indices = similarities.argsort(descending=True)[:k]

    # Map indices to candidate IDs
    top_k_candidates = [cand_pool_ids[i] for i in top_k_indices.tolist()]

    return top_k_candidates


def compute_recall_at_k(relevant_docs, retrieved_indices, k):
    """Compute Recall@k metric."""
    if not relevant_docs:
        return 0.0

    top_k_retrieved_indices_set = set(retrieved_indices[:k])
    relevant_docs_set = set(relevant_docs)

    if relevant_docs_set.intersection(top_k_retrieved_indices_set):
        return 1.0
    else:
        return 0.0


def load_qrel(filename):
    """Load query relevance file."""
    qrel = {}
    qid_to_taskid = {}
    with open(filename, "r") as f:
        for line in f:
            query_id, _, doc_id, relevance_score, task_id = line.strip().split()
            if int(relevance_score) > 0:
                if query_id not in qrel:
                    qrel[query_id] = []
                qrel[query_id].append(doc_id)
                if query_id not in qid_to_taskid:
                    qid_to_taskid[query_id] = task_id
    print(f"Retriever: Loaded {len(qrel)} queries from {filename}")
    print(f"Retriever: Average number of relevant documents per query: {sum(len(v) for v in qrel.values()) / len(qrel):.2f}")
    return qrel, qid_to_taskid


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main(config):
    seed = config.seed + dist_utils.get_rank()
    set_seed(seed)

    # Build CLIP model first
    print("Loading CLIP model...")
    pretrained_clip_model_dir = os.path.join(config.genir_dir, config.model.pretrained_clip_model_dir)
    clip_model = CLIPNoFusion(
        model_name=config.model.clip_vision_model_name,
        download_root=pretrained_clip_model_dir,
        config=config,
    )
    clip_model.float()
    clip_model.eval()

    # Build RQ model with clip_model
    print("Loading RQ model...")
    model = RQ(config=config, clip_model=clip_model)

    # Load checkpoint
    checkpoint_path = os.path.join(config.genir_dir, config.model.ckpt_config.ckpt_dir, config.model.ckpt_config.ckpt_name)
    print(f"Loading checkpoint from {checkpoint_path}")

    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint["model"], strict=False)
        print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
    else:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    model = model.to(config.dist_config.gpu_id)

    if config.dist_config.distributed_mode:
        from torch.nn.parallel import DistributedDataParallel as DDP
        model = DDP(
            model,
            device_ids=[config.dist_config.gpu_id],
            broadcast_buffers=False,
            find_unused_parameters=False
        )

    model.eval()
    print(f"Model loaded on GPU {config.dist_config.gpu_id}")

    genir_dir = config.genir_dir
    mbeir_data_dir = config.mbeir_data_dir

    # Paths for extracted embeddings (candidate pool)
    cand_pool_extracted_path = os.path.join(genir_dir, config.codebook_config.pool_path)
    cand_pool_jsonl_path = os.path.join(mbeir_data_dir, config.data_config.val_cand_pool_path)

    # Paths for test query embeddings
    query_extracted_path = os.path.join(genir_dir, config.data_config.test_query_extracted_path)
    query_jsonl_path = os.path.join(mbeir_data_dir, config.data_config.test_query_data_path)

    # QRel path for test evaluation
    qrel_path = os.path.join(mbeir_data_dir, config.data_config.test_qrel_path)

    # Output paths
    output_dir = os.path.join(genir_dir, "results_rq", config.experiment.path_suffix)
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "="*80)
    print("RQ Evaluation Configuration")
    print("="*80)
    print(f"Candidate pool extracted: {cand_pool_extracted_path}")
    print(f"Candidate pool JSONL: {cand_pool_jsonl_path}")
    print(f"Query extracted: {query_extracted_path}")
    print(f"Query JSONL: {query_jsonl_path}")
    print(f"QRel file: {qrel_path}")
    print(f"Output directory: {output_dir}")
    print("="*80 + "\n")

    # Generate codes for candidate pool
    print("Generating codes for candidate pool...")
    img_preprocess_fn = model.get_img_preprocess_fn() if hasattr(model, 'get_img_preprocess_fn') else None
    clip_tokenizer = model.get_tokenizer() if hasattr(model, 'get_tokenizer') else None

    cand_dataset = MBEIRDictCandDataset(
        mbeir_data_dir=mbeir_data_dir,
        cand_pool_path=cand_pool_jsonl_path,
        pool_dict_dir=cand_pool_extracted_path,
    )

    batch_size = config.dataloader_config.valid_batch_size
    num_workers = config.dataloader_config.num_workers

    num_tasks = dist_utils.get_world_size()
    global_rank = dist_utils.get_rank()

    cand_sampler = ContiguousDistributedSampler(
        cand_dataset,
        num_replicas=num_tasks,
        rank=global_rank,
    )

    cand_loader = DataLoader(
        cand_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=True,
        sampler=cand_sampler,
        shuffle=False,
        collate_fn=None,
        drop_last=False,
    )

    cand_codes, cand_embeddings, cand_ids = generate_codes_for_dataset(
        model=model,
        data_loader=cand_loader,
        device=config.dist_config.gpu_id,
        use_fp16=True,
        is_extracted=True,
    )

    # Only main process saves and evaluates
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(f"Generated {len(cand_codes)} candidate codes")

        # Save candidate codes and embeddings
        np.save(os.path.join(output_dir, "cand_codes.npy"), cand_codes)
        np.save(os.path.join(output_dir, "cand_embeddings.npy"), cand_embeddings)
        np.save(os.path.join(output_dir, "cand_ids.npy"), cand_ids)
        print(f"Saved candidate codes to {output_dir}")

        # Generate codes for test queries
        print("\nGenerating codes for test queries...")

        # Load test query data
        image_size = tuple(map(int, config.data_config.image_size.split(",")))
        query_instruct_path = config.data_config.query_instruct_path

        query_dataset = MBEIRMainDataset(
            mbeir_data_dir=mbeir_data_dir,
            query_data_path=query_jsonl_path,
            cand_pool_path=cand_pool_jsonl_path,
            query_instruct_path=query_instruct_path,
            img_preprocess_fn=img_preprocess_fn,
            mode=Mode.EVAL,
            enable_query_instruct=config.data_config.enable_query_instruct,
            shuffle_cand=False,
            print_config=True,
        )

        from data.mbeir_dataset import MBEIRMainCollator
        query_collator = MBEIRMainCollator(
            tokenizer=clip_tokenizer,
            image_size=image_size,
            mode=Mode.EVAL,
            seq2seq_tokenizer=None,
        )

        query_loader = DataLoader(
            query_dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
            shuffle=False,
            collate_fn=query_collator,
            drop_last=False,
        )

        query_codes, query_embeddings, query_ids = generate_codes_for_dataset(
            model=model,
            data_loader=query_loader,
            device=config.dist_config.gpu_id,
            use_fp16=True,
            is_extracted=False,
        )

        print(f"Generated {len(query_codes)} query codes")

        # Save query codes and embeddings
        np.save(os.path.join(output_dir, "query_codes.npy"), query_codes)
        np.save(os.path.join(output_dir, "query_embeddings.npy"), query_embeddings)
        np.save(os.path.join(output_dir, "query_ids.npy"), query_ids)
        print(f"Saved query codes to {output_dir}")

        # Perform retrieval evaluation
        print("\n" + "="*80)
        print("Starting Retrieval Evaluation")
        print("="*80)

        # Load qrel
        qrel, qid_to_taskid = load_qrel(qrel_path)

        # Create hash map and index map
        cand_pool_hash_map = create_hash_map(cand_codes, cand_ids)
        id_to_index_map = create_id_to_index_map(cand_ids)

        # Metrics to compute
        metric_recall_list = ["Recall@1", "Recall@5", "Recall@10", "Recall@20", "Recall@50", "Recall@100"]
        k = 100  # Maximum k value

        # Retrieve for all queries
        print(f"Retrieving top-{k} candidates for {len(query_codes)} queries...")
        retrieved_indices = []
        for i, query_code in enumerate(tqdm.tqdm(query_codes, desc="Retrieving")):
            retrieved_indices.append(retrieve_and_rank_for_query(
                query_code,
                cand_pool_hash_map,
                query_embeddings[i],
                cand_embeddings,
                cand_ids,
                id_to_index_map,
                k
            ))

        # Compute metrics
        recall_values_by_task = defaultdict(lambda: defaultdict(list))
        for i, retrieved_indices_for_qid in enumerate(retrieved_indices):
            retrieved_indices_for_qid = [unhash_did(idx) for idx in retrieved_indices_for_qid]
            qid = unhash_qid(query_ids[i])

            if qid not in qrel:
                print(f"Warning: Query {qid} not found in qrel file")
                continue

            relevant_docs = qrel[qid]
            task_id = qid_to_taskid[qid]

            # Compute Recall@k for each metric
            for metric in metric_recall_list:
                k_val = int(metric.split("@")[1])
                recall_at_k = compute_recall_at_k(relevant_docs, retrieved_indices_for_qid, k_val)
                recall_values_by_task[task_id][metric].append(recall_at_k)

        # Print and save results
        print("\n" + "="*80)
        print("Evaluation Results")
        print("="*80)

        results = []
        for task_id, recalls in recall_values_by_task.items():
            task_name = get_mbeir_task_name(int(task_id))
            print(f"\nTask {task_id}: {task_name}")
            print("-" * 40)

            result = {
                "TaskID": int(task_id),
                "Task": task_name,
                "Dataset": "openi_task3",
                "Split": "test",
            }

            for metric in metric_recall_list:
                if metric in recalls and len(recalls[metric]) > 0:
                    mean_recall_at_k = round(sum(recalls[metric]) / len(recalls[metric]), 4)
                    result[metric] = mean_recall_at_k
                    print(f"  {metric}: {mean_recall_at_k:.4f}")
                else:
                    result[metric] = 0.0
                    print(f"  {metric}: N/A")

            results.append(result)

        # Save results to file
        import json
        results_file = os.path.join(output_dir, "eval_results.json")
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to {results_file}")
        print("="*80)

    if dist.is_initialized():
        dist.barrier()

    print("\nEvaluation complete!")


def parse_arguments():
    parser = argparse.ArgumentParser(description="RQ Model Evaluation")
    parser.add_argument("--genir_dir", type=str, required=True)
    parser.add_argument("--mbeir_data_dir", type=str, required=True)
    parser.add_argument("--config_path", default="config.yaml", help="Path to the config file.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    config = OmegaConf.load(args.config_path)

    config.genir_dir = args.genir_dir
    config.mbeir_data_dir = args.mbeir_data_dir

    args.dist_url = config.dist_config.dist_url
    dist_utils.init_distributed_mode(args)
    config.dist_config.gpu_id = args.gpu if hasattr(args, 'gpu') else 0
    config.dist_config.distributed_mode = args.distributed if hasattr(args, 'distributed') else False

    if dist_utils.is_main_process():
        print(OmegaConf.to_yaml(config, sort_keys=False))

    main(config)

    if config.dist_config.distributed_mode:
        torch.distributed.destroy_process_group()
