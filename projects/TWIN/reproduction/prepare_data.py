#!/usr/bin/env python3
"""
Convert the raw TWIN dataset into verl-compatible training parquet files.

Input:  Raw HuggingFace TWIN parquet with columns:
        pair_id, question, answer, image_1, image_2, idx, supercategory, category, type, source_json

Output: Two parquet files (train.parquet, test.parquet) with verl schema:
        data_source, prompt, images, ability, reward_model, extra_info

Images are stored as file-path dicts (not embedded bytes) since they reside on
shared storage — this keeps parquet files small (~20 MB instead of ~8 GB).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Image resize logic (matches original TWIN: cap longest side at 512 px)
# ---------------------------------------------------------------------------

def get_resized_dims(width: int, height: int, max_side: int = 512) -> tuple[int, int]:
    """Return (resized_width, resized_height) keeping aspect ratio."""
    if max(width, height) <= max_side:
        return width, height
    if width >= height:
        new_w = max_side
        new_h = int(round(height * max_side / width))
    else:
        new_h = max_side
        new_w = int(round(width * max_side / height))
    return max(new_w, 1), max(new_h, 1)


def build_dim_cache(images_dir: str, df: pd.DataFrame, max_side: int) -> dict[str, tuple[int, int]]:
    """Open each unique image file once and cache its resized dimensions."""
    # Collect unique filenames from both image columns
    filenames: set[str] = set()
    for col in ("image_1", "image_2"):
        for raw_path in df[col]:
            filenames.add(os.path.basename(raw_path))

    cache: dict[str, tuple[int, int]] = {}
    missing = []
    for fname in tqdm(sorted(filenames), desc="Scanning images"):
        full_path = os.path.join(images_dir, fname)
        if not os.path.isfile(full_path):
            missing.append(fname)
            continue
        with Image.open(full_path) as img:
            w, h = img.size
        rw, rh = get_resized_dims(w, h, max_side)
        cache[fname] = (rw, rh)

    if missing:
        print(f"WARNING: {len(missing)} image files not found (first 5: {missing[:5]})", file=sys.stderr)

    print(f"Cached dimensions for {len(cache)} unique images")
    return cache


# ---------------------------------------------------------------------------
# Row conversion
# ---------------------------------------------------------------------------

def convert_row(
    row: pd.Series,
    images_dir: str,
    dim_cache: dict[str, tuple[int, int]],
    index: int,
) -> dict:
    """Convert a raw TWIN row into verl-compatible schema."""
    fname1 = os.path.basename(row["image_1"])
    fname2 = os.path.basename(row["image_2"])
    path1 = os.path.join(images_dir, fname1)
    path2 = os.path.join(images_dir, fname2)

    w1, h1 = dim_cache.get(fname1, (512, 512))
    w2, h2 = dim_cache.get(fname2, (512, 512))

    return {
        "data_source": "glab-caltech/TWIN",
        "prompt": [
            {
                "role": "user",
                "content": f"<image>\n<image>\n\n{row['question']}",
            }
        ],
        "images": [
            {"image": path1, "resized_height": h1, "resized_width": w1},
            {"image": path2, "resized_height": h2, "resized_width": w2},
        ],
        "ability": "vision",
        "reward_model": {
            "style": "rule",
            "ground_truth": str(row["answer"]),
        },
        "extra_info": {
            "pair_id": str(row["pair_id"]),
            "index": index,
            "supercategory": str(row.get("supercategory", "")),
            "category": str(row.get("category", "")),
            "image_files": [fname1, fname2],
        },
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Prepare TWIN data for verl training")
    parser.add_argument(
        "--input_parquet",
        default="/mnt/hdfs/yemingsi/data/vlms/TWIN/data/train-00000-of-00001.parquet",
        help="Path to raw TWIN parquet file",
    )
    parser.add_argument(
        "--images_dir",
        default="/mnt/hdfs/yemingsi/data/vlms/TWIN/images",
        help="Directory containing extracted TWIN images",
    )
    parser.add_argument(
        "--output_dir",
        default="projects/TWIN/data",
        help="Output directory for train.parquet and test.parquet",
    )
    parser.add_argument("--test_size", type=int, default=5000, help="Number of samples for test split")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for shuffling")
    parser.add_argument("--max_image_side", type=int, default=512, help="Max pixels on longest image side")
    args = parser.parse_args()

    # ---- Load raw data ----
    print(f"Loading {args.input_parquet} ...")
    df = pd.read_parquet(args.input_parquet)
    print(f"  Total samples: {len(df)}")

    # ---- Build image dimension cache ----
    print(f"Scanning images in {args.images_dir} ...")
    dim_cache = build_dim_cache(args.images_dir, df, args.max_image_side)

    # ---- Shuffle and split ----
    df = df.sample(frac=1, random_state=args.seed).reset_index(drop=True)
    test_df = df.iloc[: args.test_size]
    train_df = df.iloc[args.test_size :]
    print(f"  Train: {len(train_df)}, Test: {len(test_df)}")

    # ---- Print label distribution ----
    for name, split_df in [("Train", train_df), ("Test", test_df)]:
        counts = split_df["answer"].value_counts()
        print(f"  {name} label distribution: {dict(counts)}")

    # ---- Convert and write ----
    os.makedirs(args.output_dir, exist_ok=True)

    for split_name, split_df in [("train", train_df), ("test", test_df)]:
        records = []
        start_idx = 0 if split_name == "test" else args.test_size
        for i, (_, row) in enumerate(tqdm(split_df.iterrows(), total=len(split_df), desc=f"Converting {split_name}")):
            records.append(convert_row(row, args.images_dir, dim_cache, index=start_idx + i))

        out_path = os.path.join(args.output_dir, f"{split_name}.parquet")
        table = pa.Table.from_pylist(records)
        pq.write_table(table, out_path)
        print(f"  Wrote {len(records)} records to {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
