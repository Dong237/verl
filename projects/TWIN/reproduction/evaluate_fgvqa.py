#!/usr/bin/env python3
"""
Evaluate a trained TWIN model on the FGVQA benchmark using vLLM.

Loads the FGVQA parquet (images embedded as bytes), runs greedy inference,
extracts <answer> tags, and reports per-source and overall accuracy.

Usage:
    python projects/TWIN/evaluate_fgvqa.py \
        --model_path projects/TWIN/checkpoints/global_step_40 \
        --data_path /mnt/hdfs/yemingsi/data/vlms/FGVQA/data/test-00000-of-00001.parquet
"""

from __future__ import annotations

import argparse
import json
import os
import re
import string
import sys
from collections import defaultdict
from io import BytesIO

import pandas as pd
from PIL import Image
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Answer extraction (same logic as training/reward.py)
# ---------------------------------------------------------------------------

ANSWER_PATTERN = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.IGNORECASE | re.DOTALL)
PUNCT_TRANSLATOR = str.maketrans("", "", string.punctuation)


def extract_answer(text: str) -> str | None:
    if not text:
        return None
    matches = ANSWER_PATTERN.findall(text)
    return matches[-1].strip() if matches else None


def normalize_label(label: str | None) -> str | None:
    if label is None:
        return None
    normalized = label.strip().lower().translate(PUNCT_TRANSLATOR).strip()
    return normalized or None


# ---------------------------------------------------------------------------
# Image helpers
# ---------------------------------------------------------------------------

def decode_image(img_obj: dict, max_side: int = 512) -> Image.Image:
    """Decode an FGVQA image dict (with 'bytes' key) to a resized PIL Image."""
    raw_bytes = img_obj.get("bytes")
    if raw_bytes is None:
        raise ValueError("Image object has no 'bytes' key")
    pil_img = Image.open(BytesIO(raw_bytes)).convert("RGB")

    w, h = pil_img.size
    if max(w, h) > max_side:
        if w >= h:
            new_w = max_side
            new_h = max(1, int(round(h * max_side / w)))
        else:
            new_h = max_side
            new_w = max(1, int(round(w * max_side / h)))
        pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)

    return pil_img


# ---------------------------------------------------------------------------
# Build chat messages for a sample
# ---------------------------------------------------------------------------

def build_messages(question: str, images: list[Image.Image]) -> list[dict]:
    """Build a chat message list with <image> placeholders replaced by image content."""
    placeholders = "\n".join(["<image>"] * len(images))
    content_parts = []
    for img in images:
        content_parts.append({"type": "image", "image": img})
    content_parts.append({"type": "text", "text": f"\n\n{question}"})

    return [{"role": "user", "content": content_parts}]


# ---------------------------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate on FGVQA benchmark")
    parser.add_argument("--model_path", required=True, help="Path to trained model checkpoint or HF model ID")
    parser.add_argument(
        "--data_path",
        default="/mnt/hdfs/yemingsi/data/vlms/FGVQA/data/test-00000-of-00001.parquet",
        help="Path to FGVQA parquet file",
    )
    parser.add_argument("--output_path", default="projects/TWIN/eval_results.json", help="Path to save results JSON")
    parser.add_argument("--tensor_parallel_size", type=int, default=2, help="Tensor parallel size for vLLM")
    parser.add_argument("--max_new_tokens", type=int, default=2048, help="Max tokens to generate")
    parser.add_argument("--max_image_side", type=int, default=512, help="Max pixels on longest image side")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.8, help="GPU memory utilization for vLLM")
    args = parser.parse_args()

    # ---- Load data ----
    print(f"Loading FGVQA data from {args.data_path} ...")
    df = pd.read_parquet(args.data_path)
    print(f"  Total samples: {len(df)}")
    print(f"  Sources: {df['dataset_source'].value_counts().to_dict()}")

    # ---- Initialize vLLM ----
    print(f"Loading model from {args.model_path} ...")
    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    processor = AutoProcessor.from_pretrained(args.model_path, trust_remote_code=True)
    llm = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        trust_remote_code=True,
        limit_mm_per_prompt={"image": 4},
    )
    sampling_params = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    # ---- Process samples ----
    print("Building prompts ...")
    all_prompts = []
    all_images = []
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Building prompts"):
        images_raw = row["images"]
        pil_images = [decode_image(img, args.max_image_side) for img in images_raw]
        messages = build_messages(row["question"], pil_images)

        prompt_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        all_prompts.append(prompt_text)
        all_images.append(pil_images)

    # ---- Build vLLM inputs ----
    print("Preparing vLLM inputs ...")
    from vllm import TextPrompt
    from vllm.multimodal import MultiModalDataDict

    vllm_inputs = []
    for prompt_text, pil_imgs in zip(all_prompts, all_images):
        mm_data: MultiModalDataDict = {"image": pil_imgs}
        vllm_inputs.append(TextPrompt(prompt=prompt_text, multi_modal_data=mm_data))

    # ---- Run inference ----
    print(f"Running inference on {len(vllm_inputs)} samples ...")
    outputs = llm.generate(vllm_inputs, sampling_params=sampling_params)

    # ---- Extract answers and compute accuracy ----
    print("Computing results ...")
    per_source: dict[str, dict] = defaultdict(lambda: {"correct": 0, "total": 0, "samples": []})
    total_correct = 0

    for i, output in enumerate(tqdm(outputs, desc="Scoring")):
        row = df.iloc[i]
        generated_text = output.outputs[0].text

        predicted_raw = extract_answer(generated_text)
        predicted = normalize_label(predicted_raw)
        target = normalize_label(str(row["answer"]))

        correct = predicted is not None and target is not None and predicted == target
        if correct:
            total_correct += 1

        source = row["dataset_source"]
        per_source[source]["total"] += 1
        if correct:
            per_source[source]["correct"] += 1
        per_source[source]["samples"].append({
            "sample_id": str(row.get("sample_id", i)),
            "predicted": predicted_raw,
            "ground_truth": str(row["answer"]),
            "correct": correct,
        })

    # ---- Build results ----
    overall_acc = total_correct / len(df) if len(df) > 0 else 0.0
    per_source_summary = {}
    for source, data in sorted(per_source.items()):
        acc = data["correct"] / data["total"] if data["total"] > 0 else 0.0
        per_source_summary[source] = {
            "accuracy": round(acc, 4),
            "correct": data["correct"],
            "total": data["total"],
        }

    results = {
        "model_path": args.model_path,
        "data_path": args.data_path,
        "overall_accuracy": round(overall_acc, 4),
        "overall_correct": total_correct,
        "overall_total": len(df),
        "per_source": per_source_summary,
    }

    # ---- Print summary ----
    print("\n" + "=" * 60)
    print(f"FGVQA Evaluation Results — {os.path.basename(args.model_path)}")
    print("=" * 60)
    print(f"{'Source':<30} {'Accuracy':>10} {'Correct':>10} {'Total':>8}")
    print("-" * 60)
    for source, info in sorted(per_source_summary.items()):
        print(f"{source:<30} {info['accuracy']:>10.4f} {info['correct']:>10} {info['total']:>8}")
    print("-" * 60)
    print(f"{'OVERALL':<30} {overall_acc:>10.4f} {total_correct:>10} {len(df):>8}")
    print("=" * 60)

    # ---- Save results ----
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)

    # Save summary (without per-sample details for readability)
    with open(args.output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {args.output_path}")

    # Save detailed per-sample results
    detailed_path = args.output_path.replace(".json", "_detailed.json")
    detailed_results = dict(results)
    for source, data in per_source.items():
        detailed_results.setdefault("per_source_detailed", {})[source] = data["samples"]
    with open(detailed_path, "w") as f:
        json.dump(detailed_results, f, indent=2)
    print(f"Detailed results saved to {detailed_path}")


if __name__ == "__main__":
    main()
