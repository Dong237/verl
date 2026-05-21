# TWIN Reproduction on Qwen3.5 with verl 0.8.0

Reproduces the [TWIN paper](https://arxiv.org/abs/2512.23592) (*Same or Not? Enhancing Visual Perception in Vision-Language Models*) training pipeline on **Qwen3.5-4B** and **Qwen3.5-9B** using the current verl codebase (v0.8.0.dev), not the original twin-verl fork.

## Quick Start

```bash
# 1. Prepare data
bash projects/TWIN/reproduction/prepare_data.sh

# 2. Train (Qwen3.5-4B, default)
bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh

# 2b. Train (Qwen3.5-9B)
MODEL_PATH=Qwen/Qwen3.5-9B bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh

# 3. Evaluate on FGVQA
bash projects/TWIN/reproduction/evaluate_fgvqa.sh projects/TWIN/reproduction/checkpoints/global_step_40
```

## Prerequisites

- Python 3.10+
- verl 0.8.0.dev (this repository)
- vLLM with vision support
- NVIDIA H20 GPUs (96 GB) — 8 per node, up to 4 nodes
- W&B account (for logging; set `WANDB_API_KEY` or `trainer.logger='["console"]'` to disable)
- Data downloaded at:
  - `/mnt/hdfs/yemingsi/data/vlms/TWIN/` (training)
  - `/mnt/hdfs/yemingsi/data/vlms/FGVQA/` (evaluation)

---

## Files Overview

| File | Purpose |
|------|---------|
| `prepare_data.py` | Convert raw TWIN parquet to verl training format |
| `prepare_data.sh` | Launcher for data preprocessing |
| `run_grpo_qwen3_5.sh` | GRPO training script (parameterized for 4B / 9B) |
| `evaluate_fgvqa.py` | Standalone vLLM evaluation on FGVQA benchmark |
| `evaluate_fgvqa.sh` | Launcher for evaluation |
| `../training/reward.py` | Reward function (binary answer match, in parent TWIN dir) |

---

## Step 1: Data Preparation

### What it does

Converts the raw HuggingFace TWIN parquet into the verl-compatible schema:

| Raw Column | verl Column | Transformation |
|------------|------------|----------------|
| — | `data_source` | Literal `"glab-caltech/TWIN"` |
| `question` | `prompt` | `[{"role": "user", "content": "<image>\n<image>\n\n{question}"}]` |
| `image_1`, `image_2` | `images` | List of dicts: `{"image": "/full/path.jpg", "resized_height": H, "resized_width": W}` |
| — | `ability` | Literal `"vision"` |
| `answer` | `reward_model` | `{"style": "rule", "ground_truth": answer}` |
| `pair_id`, `idx`, etc. | `extra_info` | Metadata dict |

### Key decisions

- **Images stored as file path references** (not embedded bytes). The images are on shared storage (`/mnt/hdfs/`), so path references keep parquets small (~20 MB vs ~8 GB). verl's `rl_dataset.py` passes dict images to `qwen_vl_utils.fetch_image()` which handles file paths.
- **Max image side = 512 px** (matching original TWIN).
- **Split**: Shuffle with seed=42, first 5,000 → test, remainder → train (matching original).
- **No binary label balancing**: Original fork had `balance_binary_labels=True` which doesn't exist in current verl. GRPO's group-normalized advantage estimation handles label imbalance naturally.

### Customization

```bash
# Use different split sizes or image resolution
bash projects/TWIN/reproduction/prepare_data.sh \
    --test_size 10000 \
    --max_image_side 1024
```

---

## Step 2: Training

### What it does

Runs GRPO training via `verl.trainer.main_ppo` with the TWIN paper's hyperparameters, adapted to the current verl config API.

### Hyperparameters (preserved from TWIN)

| Parameter | Value | Notes |
|-----------|-------|-------|
| Algorithm | GRPO | Group Relative Policy Optimization |
| Learning rate | 1e-6 | Same for both 4B and 9B (all verl examples 4B–397B use 1e-6 for GRPO) |
| Train batch size | 480 | |
| PPO mini-batch size | 480 | |
| Rollout N | 5 | Samples per prompt |
| KL loss coef | 0.01 | |
| KL loss type | low_var_kl | |
| Entropy coef | 0 | |
| KL in reward | False | |
| Max prompt length | 2048 | |
| Max response length | 2048 | |
| Epochs | 1 | |
| Save frequency | 40 steps | |
| Test frequency | 20 steps | |
| Tensor parallel | 2 | |
| GPU memory util | 0.6 | |
| Gradient checkpointing | True | |
| Activation offload | True | |
| Ref param offload | True | |

### Learning rate rationale

All verl GRPO example scripts (Qwen3-4B, Qwen3-8B, Qwen3-VL-8B, Qwen3.5-27B, Qwen3.5-35B, Qwen3.5-122B, Qwen3-235B) uniformly use `1e-6`. GRPO's group-normalized advantage estimator makes training less sensitive to LR scaling compared to supervised fine-tuning. Both 4B and 9B use `1e-6`, with env var override available (`ACTOR_LR=5e-7`).

### Customization

```bash
# Multi-node training (2 nodes)
NNODES=2 bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh

# Smoke test (fast sanity check)
bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh \
    data.train_batch_size=16 \
    trainer.total_epochs=1 \
    trainer.save_freq=1 \
    trainer.test_freq=1

# Adjust LR for 9B if needed
ACTOR_LR=5e-7 MODEL_PATH=Qwen/Qwen3.5-9B bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh

# Disable W&B
bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh trainer.logger='["console"]'
```

---

## Step 3: Evaluation

### What it does

Runs standalone vLLM inference on the FGVQA benchmark (12,000 samples, 6 sub-benchmarks), extracts `<answer>` tags, and computes per-source accuracy.

### FGVQA sub-benchmarks

| Source | Task | Samples |
|--------|------|---------|
| `twin` | Same product identification | 2,000 |
| `fgvqa_cub` | Same bird species | 2,000 |
| `fgvqa_google_landmarks` | Same landmark | 2,000 |
| `fgvqa_met` | Same artwork | 2,000 |
| `fgvqa_ilias` | Same product (ILIAS) | 2,000 |
| `fgvqa_inquire` | Same biological species | 2,000 |

### Output

- `eval_results.json` — Summary with per-source accuracy
- `eval_results_detailed.json` — Per-sample predictions
- Console table with accuracy breakdown

### Customization

```bash
# Evaluate baseline (untrained model)
bash projects/TWIN/reproduction/evaluate_fgvqa.sh Qwen/Qwen3.5-4B

# Custom output path
bash projects/TWIN/reproduction/evaluate_fgvqa.sh /path/to/checkpoint \
    --output_path results/my_eval.json
```

---

## Differences from Original TWIN

The original TWIN project used a fork of verl (`twin-verl`). This reproduction uses the current verl (0.8.0.dev). Key adaptations:

| Aspect | TWIN Fork | Current verl | Why |
|--------|-----------|-------------|-----|
| FSDP strategy | `fsdp` (v1) | `fsdp2` | Current verl default; fsdp2 has better performance and handles mixed precision internally |
| Micro-batching | Static `ppo_micro_batch_size_per_gpu=60` | Dynamic `use_dynamic_bsz=True` + `ppo_max_token_len_per_gpu=24576` | Dynamic batching is more memory-efficient for variable-length VLM inputs |
| Mixed precision config | `+fsdp_config.mixed_precision.param_dtype=bf16` etc. | Removed | fsdp2 handles mixed precision internally |
| `override_config.torch_dtype` | `bfloat16` | Removed | Deprecated in current verl |
| `rollout.dtype` | `bfloat16` | Removed | vLLM auto-detects dtype |
| Reward config path | `custom_reward_function.path=...` | `reward.custom_reward_function.path=...` | Config restructured under `reward` namespace |
| Reward manager config | `reward_model.reward_manager=batch` | `reward.reward_manager.name=batch` | Config restructured |
| `balance_binary_labels` | `True` | Removed | Feature doesn't exist in current verl; GRPO's group normalization handles it |
| Log prob batching | Static `log_prob_micro_batch_size_per_gpu=160` | Dynamic `log_prob_use_dynamic_bsz=True` + token budget | Consistent with dynamic batching approach |
| Batch balancing | Not present | `trainer.balance_batch=True` | Balances token count across DP ranks |

### Reward function

The existing `training/reward.py` was extended with a `compute_score_verl()` wrapper that matches verl's per-sample signature (`data_source, solution_str, ground_truth, extra_info`). The training script uses the batch reward manager with `compute_score_batched` (original function, already compatible).

---

## Troubleshooting

### OOM during training

```bash
# Reduce token budget per GPU
PPO_MAX_TOKEN_LEN_PER_GPU=16384 bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh

# Enable actor param offloading
bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh \
    actor_rollout_ref.actor.fsdp_config.param_offload=True

# Reduce GPU memory for vLLM KV cache
ROLLOUT_GPU_MEM_UTIL=0.5 bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh
```

### Image loading errors

Verify image paths are accessible from all nodes:
```bash
ls /mnt/hdfs/yemingsi/data/vlms/TWIN/images/ | head -5
```

### W&B issues

Disable W&B logging:
```bash
bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh trainer.logger='["console"]'
```

### Evaluation OOM

Reduce GPU memory utilization or increase TP:
```bash
bash projects/TWIN/reproduction/evaluate_fgvqa.sh /path/to/ckpt \
    --gpu_memory_utilization 0.6 \
    --tensor_parallel_size 4
```
