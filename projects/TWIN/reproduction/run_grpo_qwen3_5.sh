#!/usr/bin/env bash
# TWIN Reproduction — GRPO | Qwen3.5 VLM | vLLM rollout | FSDP2 training | H20 GPUs
#
# Reproduces the TWIN paper's training setup on Qwen3.5 models using current
# verl (0.8.0.dev).  All TWIN hyperparameters are preserved; infrastructure
# config is adapted from the TWIN fork to the current verl API.
#
# Usage:
#   # Qwen3.5-4B (default)
#   bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh
#
#   # Qwen3.5-9B
#   MODEL_PATH=Qwen/Qwen3.5-9B bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh
#
#   # Override any param
#   bash projects/TWIN/reproduction/run_grpo_qwen3_5.sh trainer.total_epochs=2

set -xeuo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

########################### user-adjustable ###########################

MODEL_PATH=${MODEL_PATH:-Qwen/Qwen3.5-4B}
NNODES=${NNODES:-1}
N_GPUS_PER_NODE=${N_GPUS_PER_NODE:-8}

# ---------- Data (TWIN original) ----------
TRAIN_FILE=${TRAIN_FILE:-${SCRIPT_DIR}/data/train.parquet}
TEST_FILE=${TEST_FILE:-${SCRIPT_DIR}/data/test.parquet}
MAX_PROMPT_LEN=${MAX_PROMPT_LEN:-2048}
MAX_RESPONSE_LEN=${MAX_RESPONSE_LEN:-2048}

# ---------- Hyperparameters (TWIN original) ----------
TRAIN_BATCH_SIZE=${TRAIN_BATCH_SIZE:-480}
PPO_MINI_BATCH_SIZE=${PPO_MINI_BATCH_SIZE:-480}
ROLLOUT_N=${ROLLOUT_N:-5}
ACTOR_LR=${ACTOR_LR:-1e-6}
KL_LOSS_COEF=${KL_LOSS_COEF:-0.01}
ENTROPY_COEF=${ENTROPY_COEF:-0}
TOTAL_EPOCHS=${TOTAL_EPOCHS:-1}
SAVE_FREQ=${SAVE_FREQ:-40}
TEST_FREQ=${TEST_FREQ:-20}

# ---------- Infrastructure ----------
ROLLOUT_TP=${ROLLOUT_TP:-2}
ROLLOUT_GPU_MEM_UTIL=${ROLLOUT_GPU_MEM_UTIL:-0.6}
PPO_MAX_TOKEN_LEN_PER_GPU=${PPO_MAX_TOKEN_LEN_PER_GPU:-24576}

# ---------- Logging ----------
PROJECT_NAME=${PROJECT_NAME:-TWIN}
EXPERIMENT_NAME=${EXPERIMENT_NAME:-TWIN-$(basename ${MODEL_PATH})-$(date +%Y%m%d_%H%M)}

# ---------- Reward ----------
REWARD_FILE=${REWARD_FILE:-${SCRIPT_DIR}/../training/reward.py}
REWARD_FN=${REWARD_FN:-compute_score_batched}

########################### end user-adjustable ###########################

export TOKENIZERS_PARALLELISM=false

########################### parameter arrays ###########################

DATA=(
    algorithm.adv_estimator=grpo
    algorithm.use_kl_in_reward=False

    data.train_files="${TRAIN_FILE}"
    data.val_files="${TEST_FILE}"
    data.train_batch_size=${TRAIN_BATCH_SIZE}
    data.max_prompt_length=${MAX_PROMPT_LEN}
    data.max_response_length=${MAX_RESPONSE_LEN}
    data.filter_overlong_prompts=False
    data.truncation='error'
    data.image_key=images
)

MODEL=(
    actor_rollout_ref.model.path="${MODEL_PATH}"
    actor_rollout_ref.model.use_remove_padding=True
    actor_rollout_ref.model.enable_gradient_checkpointing=True
    actor_rollout_ref.model.enable_activation_offload=True
    actor_rollout_ref.model.use_fused_kernels=True
)

ACTOR=(
    actor_rollout_ref.actor.strategy=fsdp2
    actor_rollout_ref.actor.optim.lr=${ACTOR_LR}
    actor_rollout_ref.actor.ppo_mini_batch_size=${PPO_MINI_BATCH_SIZE}
    actor_rollout_ref.actor.use_dynamic_bsz=True
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
    actor_rollout_ref.actor.use_kl_loss=True
    actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF}
    actor_rollout_ref.actor.kl_loss_type=low_var_kl
    actor_rollout_ref.actor.entropy_coeff=${ENTROPY_COEF}
    actor_rollout_ref.actor.fsdp_config.param_offload=False
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False
)

ROLLOUT=(
    actor_rollout_ref.rollout.name=vllm
    actor_rollout_ref.rollout.tensor_model_parallel_size=${ROLLOUT_TP}
    actor_rollout_ref.rollout.gpu_memory_utilization=${ROLLOUT_GPU_MEM_UTIL}
    actor_rollout_ref.rollout.enable_chunked_prefill=False
    actor_rollout_ref.rollout.enforce_eager=False
    actor_rollout_ref.rollout.free_cache_engine=True
    actor_rollout_ref.rollout.n=${ROLLOUT_N}
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
)

REF=(
    actor_rollout_ref.ref.fsdp_config.param_offload=True
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=True
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${PPO_MAX_TOKEN_LEN_PER_GPU}
)

REWARD=(
    reward.custom_reward_function.path="${REWARD_FILE}"
    reward.custom_reward_function.name="${REWARD_FN}"
    reward.reward_manager.name=batch
)

TRAINER=(
    trainer.balance_batch=True
    trainer.critic_warmup=0
    trainer.logger='["console","wandb"]'
    trainer.project_name="${PROJECT_NAME}"
    trainer.experiment_name="${EXPERIMENT_NAME}"
    trainer.n_gpus_per_node=${N_GPUS_PER_NODE}
    trainer.nnodes=${NNODES}
    trainer.save_freq=${SAVE_FREQ}
    trainer.test_freq=${TEST_FREQ}
    trainer.total_epochs=${TOTAL_EPOCHS}
    trainer.default_local_dir="${SCRIPT_DIR}/checkpoints/"
)

########################### launch ###########################

python3 -m verl.trainer.main_ppo \
    "${DATA[@]}" \
    "${MODEL[@]}" \
    "${ACTOR[@]}" \
    "${ROLLOUT[@]}" \
    "${REF[@]}" \
    "${REWARD[@]}" \
    "${TRAINER[@]}" \
    "$@"
