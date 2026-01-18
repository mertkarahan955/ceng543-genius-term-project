"""
openi_data_preprocessor.py

Module description:
    1. Convert all image files to the JPG format and resize the smaller dimension to 256.
    2. Generate candidate pool.
    3. Convert the dataset to the MBEIR format.
"""

import os
import re
import json
import argparse
import random
import pandas as pd
from glob import glob
from pathlib import Path

from utils import (
    resize_and_convert_image_to_jpg,
    is_valid_image,
    get_dataset_id,
    format_string,
    count_entries_in_file,
    generate_mbeir_format_doc_key,
    load_mbeir_format_pool_file_as_dict,
    print_mbeir_format_cand_pool_stats,
    save_list_as_jsonl,
    load_jsonl_as_list,
    print_mbeir_format_dataset_stats,
    parallel_process_image_directory,
    aggregate_candidates_for_mbeir_format_dataset,
)

OPENI_QUERY_MODALITY_IMAGE = "image"
OPENI_CANDIDATE_MODALITY_TEXT = "text"
OPENI_DATASET_ID = get_dataset_id("OpenI")
assert OPENI_DATASET_ID is not None, "Unknown dataset name!"

# Project paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
DATASET_VERSION_DIR = os.path.join(PROJECT_ROOT, "dataset", "versions", "2")
REPORTS_CSV = os.path.join(DATASET_VERSION_DIR, "indiana_reports.csv")
IMAGES_DIR = os.path.join(DATASET_VERSION_DIR, "images")


def make_report_text(findings, impression):
    """Combine findings and impression into a single report text."""
    parts = []
    if findings:
        parts.append(f"FINDINGS: {findings}")
    if impression:
        parts.append(f"IMPRESSION: {impression}")
    return " ".join(parts).strip()


def openi_to_mbeir_entry(
    openi_entry,
    candidate_pool,
    mbeir_data_dir,
    include_src_content=True,
):
    """
    Convert OpenI data format to MBEIR format.
    Sample MBEIR entry:
    {
    "qid": "11:2",
    "query_txt": null,
    "query_img_path": "mbeir_images/openi_images/1002_IM-0001-1001.jpg",
    "query_modality": "image",
    "query_src_content": "{...}"
    "pos_cand_list": ["11:1"],
    "neg_cand_list": []
    }
    """
    mbeir_entries = []

    # Note: we always store relative paths to MBEIR data directory
    img_path = openi_entry["image_path"]
    relative_img_path = os.path.join("mbeir_images", "openi_images", os.path.basename(img_path))

    if not is_valid_image(os.path.join(mbeir_data_dir, relative_img_path)):
        print(f"Warning: Invalid image: {relative_img_path}")
        return None

    # Get the corresponding report DID
    report_did = openi_entry["report_did"]

    # Generate image to text MBEIR entry
    mbeir_entry_img2txt = {
        "qid": None,  # Will be assigned later
        "query_txt": None,
        "query_img_path": relative_img_path,
        "query_modality": OPENI_QUERY_MODALITY_IMAGE,
        "query_src_content": json.dumps({
            "uid": openi_entry["uid"],
            "image_filename": os.path.basename(openi_entry["image_path"])
        }) if include_src_content else None,
        "pos_cand_list": [report_did],
        "neg_cand_list": [],
    }

    # Verify the candidate exists in pool
    if report_did not in candidate_pool:
        print(f"Warning: Cannot find candidate {report_did} for image {img_path}")
        return None

    mbeir_entries.append(mbeir_entry_img2txt)

    assert mbeir_entries, "MBEIR entries cannot be empty."
    return mbeir_entries


def openi_to_mbeir(
    openi_data,
    candidate_pool_file_path,
    mbeir_data_dir,
    include_src_content=True,
):
    """
    OpenI dataset to MBEIR format.
    """
    mbeir_entries_merged = []

    # Load candidate pool
    cand_pool_dict = load_mbeir_format_pool_file_as_dict(candidate_pool_file_path, doc_key_to_content=False, key_type="did")

    for openi_entry in openi_data:
        mbeir_entries = openi_to_mbeir_entry(
            openi_entry,
            cand_pool_dict,
            mbeir_data_dir,
            include_src_content,
        )
        if mbeir_entries:  # Skip invalid entries
            mbeir_entries_merged.extend(mbeir_entries)
    return mbeir_entries_merged


def generate_openi_candidate_pool(
    reports_csv_path,
    mbeir_data_dir,
    openi_candidate_pool_path,
    include_src_content=True,
):
    """
    Generate OpenI candidate pool in mbeir format and save it to a jsonl file.
    Candidates are radiology reports (text modality).
    """
    # Load reports CSV
    df = pd.read_csv(reports_csv_path)
    df["findings"] = df["findings"].fillna("").astype(str).str.strip()
    df["impression"] = df["impression"].fillna("").astype(str).str.strip()

    document_id = 1  # Start from 1 for document IDs
    seen_reports = {}  # To store reports that we've already seen
    uid_to_did = {}  # Map UID to DID for later use
    candidate_pool = []

    for _, row in df.iterrows():
        uid = int(row["uid"])
        findings = row["findings"]
        impression = row["impression"]

        # Create report text
        text = make_report_text(findings, impression)
        if not text:
            continue

        # Format and normalize text
        txt = format_string(text)

        # Check if we've already seen this report
        if txt in seen_reports:
            # Reuse the existing DID
            uid_to_did[uid] = seen_reports[txt]
            continue

        # Create new candidate entry
        did = f"{OPENI_DATASET_ID}:{document_id}"
        candidate_entry = {
            "did": did,
            "txt": txt,
            "img_path": None,
            "modality": OPENI_CANDIDATE_MODALITY_TEXT,
            "src_content": json.dumps({
                "uid": uid,
                "findings": findings,
                "impression": impression
            }) if include_src_content else None,
        }

        candidate_pool.append(candidate_entry)
        seen_reports[txt] = did
        uid_to_did[uid] = did
        document_id += 1

    # Save candidate pool
    save_list_as_jsonl(candidate_pool, openi_candidate_pool_path)
    print(f"Saved candidate pool to {openi_candidate_pool_path}")
    print_mbeir_format_cand_pool_stats(openi_candidate_pool_path)

    return uid_to_did


def process_openi_images(mbeir_data_dir):
    """
    Process all OpenI images: resize and convert to JPG format.
    """
    openi_images_dir = os.path.join(mbeir_data_dir, "mbeir_images", "openi_images")
    os.makedirs(openi_images_dir, exist_ok=True)

    # Find all images in source directory
    image_patterns = []
    for ext in ("png", "jpg", "jpeg", "dcm.png", "dcm.jpg"):
        pattern = os.path.join(IMAGES_DIR, "**", f"*.{ext}")
        image_patterns.extend(glob(pattern, recursive=True))

    # Ensure unique & sorted
    image_patterns = sorted(list(set(image_patterns)))
    print(f"[OpenI] Found {len(image_patterns)} image files under {IMAGES_DIR}")

    # Copy images to MBEIR directory structure first
    copied_count = 0
    for src_path in image_patterns:
        filename = os.path.basename(src_path)
        dst_path = os.path.join(openi_images_dir, filename)

        # Copy only if not already processed
        if not os.path.exists(dst_path):
            import shutil
            shutil.copy2(src_path, dst_path)
            copied_count += 1

    print(f"[OpenI] Copied {copied_count} images to {openi_images_dir}")

    # Process images in parallel
    print(f"[OpenI] Processing images (resize + JPG conversion)...")
    parallel_process_image_directory(openi_images_dir)

    # Verify processed images
    processed_images = glob(os.path.join(openi_images_dir, "*.jpg"))
    print(f"[OpenI] Successfully processed {len(processed_images)} JPG images")

    return openi_images_dir


def prepare_openi_data_for_mbeir(mbeir_data_dir, uid_to_did):
    """
    Prepare OpenI data entries for MBEIR conversion.
    Maps images to their corresponding report DIDs.
    """
    openi_images_dir = os.path.join(mbeir_data_dir, "mbeir_images", "openi_images")

    # Find all processed JPG images
    image_paths = glob(os.path.join(openi_images_dir, "*.jpg"))
    print(f"[OpenI] Found {len(image_paths)} processed JPG images")

    # Map UID -> list of image paths
    uid_to_images = {}
    bad_names = []

    for img_path in image_paths:
        base = os.path.basename(img_path)
        # Prefix before first underscore is expected UID (e.g., 1002_IM-...)
        prefix = base.split("_", 1)[0]
        # Fallback: regex for leading digits
        m = re.match(r"^(\d+)", prefix)
        if m:
            uid = int(m.group(1))
            uid_to_images.setdefault(uid, []).append(img_path)
        else:
            bad_names.append(base)

    print(f"[OpenI] UIDs with images discovered: {len(uid_to_images)}")
    if bad_names:
        print(f"[OpenI] WARNING: {len(bad_names)} filenames couldn't parse UID (sample up to 10): {bad_names[:10]}")

    # Create entries for MBEIR conversion
    openi_entries = []
    for uid, paths in uid_to_images.items():
        if uid not in uid_to_did:
            # Report doesn't exist, skip
            continue

        report_did = uid_to_did[uid]

        for img_path in sorted(paths):
            entry = {
                "uid": uid,
                "image_path": img_path,
                "report_did": report_did,
            }
            openi_entries.append(entry)

    print(f"[OpenI] Created {len(openi_entries)} image-to-report mappings")
    return openi_entries


def split_dataset(data, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15, seed=42):
    """
    Split dataset into train/val/test sets.
    Uses deterministic splitting based on seed.
    """
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, "Ratios must sum to 1.0"

    # Shuffle data deterministically
    random.seed(seed)
    data_copy = data.copy()
    random.shuffle(data_copy)

    # Calculate split indices
    total = len(data_copy)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_data = data_copy[:train_end]
    val_data = data_copy[train_end:val_end]
    test_data = data_copy[val_end:]

    print(f"[OpenI] Split: Train={len(train_data)}, Val={len(val_data)}, Test={len(test_data)}")

    return train_data, val_data, test_data


def assign_qids_to_mbeir_entries(mbeir_entries, qid_start=1):
    """
    Assign QIDs to MBEIR entries.
    """
    for idx, entry in enumerate(mbeir_entries, start=qid_start):
        entry["qid"] = f"{OPENI_DATASET_ID}:{idx}"
    return mbeir_entries


def main():
    parser = argparse.ArgumentParser(description="OpenI dataset preprocessor for GENIUS/MBEIR format")
    parser.add_argument("--mbeir_data_dir", type=str, required=True, help="MBEIR data directory")
    parser.add_argument("--enable_image_processing", action="store_true", help="Enable image processing phase")
    parser.add_argument("--enable_candidate_pool", action="store_true", help="Enable candidate pool generation")
    parser.add_argument("--enable_mbeir_conversion", action="store_true", help="Enable MBEIR format conversion")
    args = parser.parse_args()

    mbeir_data_dir = args.mbeir_data_dir

    # Task 3: image -> text
    task_name = "task3"
    openi_candidate_pool_path = os.path.join(
        mbeir_data_dir, "cand_pool", "local", f"mbeir_openi_{task_name}_cand_pool.jsonl"
    )

    # Phase 1: Image Processing
    if args.enable_image_processing:
        print("\n" + "="*80)
        print("Phase 1: Image Processing")
        print("="*80)
        process_openi_images(mbeir_data_dir)

    # Phase 2: Candidate Pool Generation
    if args.enable_candidate_pool:
        print("\n" + "="*80)
        print("Phase 2: Candidate Pool Generation")
        print("="*80)

        # Create directories
        os.makedirs(os.path.join(mbeir_data_dir, "cand_pool", "local"), exist_ok=True)

        # Generate candidate pool
        uid_to_did = generate_openi_candidate_pool(
            REPORTS_CSV,
            mbeir_data_dir,
            openi_candidate_pool_path,
            include_src_content=True,
        )

        # Save UID to DID mapping for later use
        uid_mapping_path = os.path.join(mbeir_data_dir, "openi_uid_to_did.json")
        with open(uid_mapping_path, "w") as f:
            json.dump(uid_to_did, f, indent=2)
        print(f"Saved UID to DID mapping to {uid_mapping_path}")

    # Phase 3: MBEIR Conversion
    if args.enable_mbeir_conversion:
        print("\n" + "="*80)
        print("Phase 3: MBEIR Format Conversion")
        print("="*80)

        # Load UID to DID mapping
        uid_mapping_path = os.path.join(mbeir_data_dir, "openi_uid_to_did.json")
        with open(uid_mapping_path, "r") as f:
            uid_to_did = json.load(f)
        # Convert keys back to integers
        uid_to_did = {int(k): v for k, v in uid_to_did.items()}

        # Prepare OpenI data
        openi_entries = prepare_openi_data_for_mbeir(mbeir_data_dir, uid_to_did)

        # Convert to MBEIR format
        mbeir_entries = openi_to_mbeir(
            openi_entries,
            openi_candidate_pool_path,
            mbeir_data_dir,
            include_src_content=True,
        )

        # Aggregate duplicates
        print(f"[OpenI] Aggregating duplicate queries...")
        mbeir_entries = aggregate_candidates_for_mbeir_format_dataset(mbeir_entries, print_duplicate=False)

        # Split into train/val/test
        train_entries, val_entries, test_entries = split_dataset(mbeir_entries, seed=42)

        # Assign QIDs
        train_entries = assign_qids_to_mbeir_entries(train_entries, qid_start=1)
        val_entries = assign_qids_to_mbeir_entries(val_entries, qid_start=len(train_entries) + 1)
        test_entries = assign_qids_to_mbeir_entries(test_entries, qid_start=len(train_entries) + len(val_entries) + 1)

        # Create output directories
        for split in ["train", "val", "test"]:
            os.makedirs(os.path.join(mbeir_data_dir, "query", split), exist_ok=True)

        # Save MBEIR format files
        train_path = os.path.join(mbeir_data_dir, "query", "train", f"mbeir_openi_{task_name}_train.jsonl")
        val_path = os.path.join(mbeir_data_dir, "query", "val", f"mbeir_openi_{task_name}_val.jsonl")
        test_path = os.path.join(mbeir_data_dir, "query", "test", f"mbeir_openi_{task_name}_test.jsonl")

        save_list_as_jsonl(train_entries, train_path)
        save_list_as_jsonl(val_entries, val_path)
        save_list_as_jsonl(test_entries, test_path)

        print(f"\n[OpenI] Saved MBEIR format files:")
        print(f"  Train: {train_path}")
        print(f"  Val: {val_path}")
        print(f"  Test: {test_path}")

        # Print statistics
        print("\n" + "="*80)
        print("Dataset Statistics")
        print("="*80)

        # Load candidate pool as dict for stats
        openi_cand_pool_dict = load_mbeir_format_pool_file_as_dict(
            openi_candidate_pool_path, doc_key_to_content=True, key_type="did"
        )

        print("\nTrain set:")
        print_mbeir_format_dataset_stats(train_entries, openi_cand_pool_dict)
        print("\nValidation set:")
        print_mbeir_format_dataset_stats(val_entries, openi_cand_pool_dict)
        print("\nTest set:")
        print_mbeir_format_dataset_stats(test_entries, openi_cand_pool_dict)

    print("\n" + "="*80)
    print("OpenI preprocessing completed successfully!")
    print("="*80)


if __name__ == "__main__":
    main()
