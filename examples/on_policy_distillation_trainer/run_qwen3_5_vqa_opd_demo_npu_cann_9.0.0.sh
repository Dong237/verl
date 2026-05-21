#!/usr/bin/env bash
# set -euo pipefail

# OPD/GKD launcher for prepared OCR-Doc VQA data on Ascend 910 NPU nodes.
#
# Expected data package:
#   /mnt/hdfs/yemingsi/data/vlms/ocr_doc_vqa_gkd_verl/train_files.txt
#   /mnt/hdfs/yemingsi/data/vlms/ocr_doc_vqa_gkd_verl/val_files.txt
#
# Run this from the verl repo on the Ray head node after all Ray workers join.
# For a first smoke test:
#   TRAIN_MAX_SAMPLES=128 VAL_MAX_SAMPLES=32 SAVE_FREQ=-1 TEST_FREQ=-1 \
#   bash examples/on_policy_distillation_trainer/run_qwen3_5_2b_9b_ocr_doc_vqa_opd_npu.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

# Save strict mode and relax it for vendor env scripts.
set +e
set +u

if [[ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

if [[ -f /usr/local/Ascend/nnal/atb/set_env.sh ]]; then
  source /usr/local/Ascend/nnal/atb/set_env.sh
fi

# Restore strict mode for our script.
set -euo pipefail

export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES:-1}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1500}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
if [[ "${USE_HCCL_AIV:-0}" == "1" ]]; then
  export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
else
  unset HCCL_OP_EXPANSION_MODE
fi
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARN}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"
export VERL_VLLM_SHM_TRANSFER_CHUNK_MB="${VERL_VLLM_SHM_TRANSFER_CHUNK_MB:-64}"

DATA_DIR="${DATA_DIR:-/mnt/hdfs/yemingsi/data/vlms/ocr_doc_vqa_gkd_verl}"
TRAIN_FILE="${TRAIN_FILE:-$(<"${DATA_DIR}/train_files_demo.txt")}"
VAL_FILE="${VAL_FILE:-$(<"${DATA_DIR}/val_files_demo.txt")}"

STUDENT_MODEL="${STUDENT_MODEL:-/mnt/bn/youxiang-hl/models_gen/Qwen3.5-2B}"
TEACHER_MODEL="${TEACHER_MODEL:-/mnt/bn/youxiang-hl/models_gen/Qwen3.5-2B}"
REWARD_FN="${REWARD_FN:-${REPO_ROOT}/examples/on_policy_distillation_trainer/zero_reward.py}"

PROJECT_NAME="${PROJECT_NAME:-qwen3_5_ocr_doc_vqa_opd}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_5_2b_from_9b_opd_npu}"
CKPTS_DIR="${CKPTS_DIR:-${REPO_ROOT}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_DIR="${WANDB_DIR:-${CKPTS_DIR}/wandb}"

# Node/resource layout. On 16-NPU nodes, this reserves half for student and half for teacher.
NNODES="${NNODES:-1}"
NPUS_PER_NODE="${NPUS_PER_NODE:-16}"
STUDENT_NPUS_PER_NODE="${STUDENT_NPUS_PER_NODE:-8}"
TEACHER_NPUS_PER_NODE="${TEACHER_NPUS_PER_NODE:-8}"
if (( STUDENT_NPUS_PER_NODE + TEACHER_NPUS_PER_NODE > NPUS_PER_NODE )); then
  echo "student + teacher NPUs per node exceeds visible NPUs per node." >&2
  exit 1
fi

# Rollout/teacher parallelism. Teacher TP=4 gives two 9B teacher replicas per 16-NPU node with the defaults.
ROLLOUT_NAME="${ROLLOUT_NAME:-vllm}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
TEACHER_TP_SIZE="${TEACHER_TP_SIZE:-4}"
DISTILLATION_WORKERS="${DISTILLATION_WORKERS:-8}"

# OCR/document VQA has image-heavy prompts. Increase MAX_PROMPT_LENGTH if filtering drops too much data.
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
MAX_NUM_TOKENS="${MAX_NUM_TOKENS:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
# Keep this below 2 GB for Ascend smoke tests. The vLLM weight-update path
# allocates one contiguous uint8 NPU buffer and large buffers can hit MTE
# address range failures during bucket copy/load.
UPDATE_WEIGHTS_BUCKET_MB="${UPDATE_WEIGHTS_BUCKET_MB:-1024}"

DEFAULT_TRAIN_PROMPT_BSZ="$((STUDENT_NPUS_PER_NODE * NNODES * 4))"
TRAIN_PROMPT_BSZ="${TRAIN_PROMPT_BSZ:-${DEFAULT_TRAIN_PROMPT_BSZ}}"
PPO_MINI_BSZ="${PPO_MINI_BSZ:-${TRAIN_PROMPT_BSZ}}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
FILTER_OVERLONG_PROMPTS="${FILTER_OVERLONG_PROMPTS:-True}"
FILTER_WORKERS="${FILTER_WORKERS:-32}"

# OPD default: token-level sampled KL estimator as policy-gradient signal.
# For direct supervised GKD instead, run with:
#   DISTILLATION_LOSS_MODE=k3 DISTILLATION_USE_POLICY_GRADIENT=False
DISTILLATION_LOSS_MODE="${DISTILLATION_LOSS_MODE:-k1}"
DISTILLATION_USE_POLICY_GRADIENT="${DISTILLATION_USE_POLICY_GRADIENT:-True}"
DISTILLATION_TOPK="${DISTILLATION_TOPK:-64}"

LR="${LR:-1e-6}"
ACTOR_STRATEGY="${ACTOR_STRATEGY:-fsdp2}"
GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-3}"
SAVE_FREQ="${SAVE_FREQ:-500}"
TEST_FREQ="${TEST_FREQ:--1}"
LOGGER="${LOGGER:-['console','wandb']}"
RESUME_MODE="${RESUME_MODE:-auto}"

mkdir -p "${CKPTS_DIR}" "${WANDB_DIR}" logs
start_time="$(date +%Y%m%d_%H%M%S)"

echo "DATA_DIR=${DATA_DIR}"
echo "TRAIN_FILE=${TRAIN_FILE}"
echo "VAL_FILE=${VAL_FILE}"
echo "STUDENT_MODEL=${STUDENT_MODEL}"
echo "TEACHER_MODEL=${TEACHER_MODEL}"
echo "NNODES=${NNODES}, visible NPUs/node=${NPUS_PER_NODE}, student NPUs/node=${STUDENT_NPUS_PER_NODE}, teacher NPUs/node=${TEACHER_NPUS_PER_NODE}"
echo "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"
echo "ACTOR_STRATEGY=${ACTOR_STRATEGY}, HCCL_OP_EXPANSION_MODE=${HCCL_OP_EXPANSION_MODE:-<unset>}"
echo "MAX_NUM_TOKENS=${MAX_NUM_TOKENS}, UPDATE_WEIGHTS_BUCKET_MB=${UPDATE_WEIGHTS_BUCKET_MB}, VERL_VLLM_SHM_TRANSFER_CHUNK_MB=${VERL_VLLM_SHM_TRANSFER_CHUNK_MB}"

python3 -m verl.trainer.main_ppo \
  --config-path=config \
  --config-name=ppo_trainer.yaml \
  data.train_files="${TRAIN_FILE}" \
  data.val_files="${VAL_FILE}" \
  data.prompt_key=prompt \
  data.image_key=images \
  data.train_batch_size="${TRAIN_PROMPT_BSZ}" \
  data.val_batch_size="${VAL_BATCH_SIZE}" \
  data.train_max_samples="${TRAIN_MAX_SAMPLES}" \
  data.val_max_samples="${VAL_MAX_SAMPLES}" \
  data.max_prompt_length="${MAX_PROMPT_LENGTH}" \
  data.max_response_length="${MAX_RESPONSE_LENGTH}" \
  data.filter_overlong_prompts="${FILTER_OVERLONG_PROMPTS}" \
  data.filter_overlong_prompts_workers="${FILTER_WORKERS}" \
  data.truncation=error \
  data.shuffle=True \
  data.return_raw_input_ids=True \
  data.return_raw_chat=True \
  data.trust_remote_code=True \
  actor_rollout_ref.model.path="${STUDENT_MODEL}" \
  actor_rollout_ref.model.trust_remote_code=True \
  actor_rollout_ref.model.use_remove_padding=True \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_fused_kernels=False \
  actor_rollout_ref.actor.strategy="${ACTOR_STRATEGY}" \
  actor_rollout_ref.actor.optim.lr="${LR}" \
  actor_rollout_ref.actor.ppo_mini_batch_size="${PPO_MINI_BSZ}" \
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="${MAX_NUM_TOKENS}" \
  actor_rollout_ref.actor.use_dynamic_bsz=False \
  actor_rollout_ref.actor.use_kl_loss=False \
  actor_rollout_ref.actor.entropy_coeff=0 \
  actor_rollout_ref.actor.use_torch_compile=False \
  actor_rollout_ref.actor.fsdp_config.param_offload=False \
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
  actor_rollout_ref.actor.ulysses_sequence_parallel_size=1 \
  actor_rollout_ref.nccl_timeout=3600 \
  actor_rollout_ref.rollout.name="${ROLLOUT_NAME}" \
  actor_rollout_ref.rollout.mode=async \
  actor_rollout_ref.rollout.tensor_model_parallel_size="${ROLLOUT_TP_SIZE}" \
  actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
  actor_rollout_ref.rollout.calculate_log_probs=False \
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1 \
  actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=False \
  actor_rollout_ref.rollout.max_model_len="${MAX_NUM_TOKENS}" \
  actor_rollout_ref.rollout.max_num_batched_tokens="${MAX_NUM_TOKENS}" \
  actor_rollout_ref.rollout.max_num_seqs="${MAX_NUM_SEQS}" \
  actor_rollout_ref.rollout.n=1 \
  actor_rollout_ref.rollout.free_cache_engine=True \
  actor_rollout_ref.rollout.enforce_eager=True \
  actor_rollout_ref.rollout.enable_chunked_prefill=False \
  actor_rollout_ref.rollout.enable_prefix_caching=False \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="${UPDATE_WEIGHTS_BUCKET_MB}" \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  distillation.enabled=True \
  distillation.num_workers="${DISTILLATION_WORKERS}" \
  distillation.distillation_loss.loss_mode="${DISTILLATION_LOSS_MODE}" \
  distillation.distillation_loss.topk="${DISTILLATION_TOPK}" \
  distillation.distillation_loss.loss_max_clamp=10.0 \
  distillation.distillation_loss.log_prob_min_clamp=-10.0 \
  distillation.distillation_loss.use_task_rewards=False \
  distillation.distillation_loss.use_policy_gradient="${DISTILLATION_USE_POLICY_GRADIENT}" \
  distillation.teacher_model.enable_resource_pool=True \
  distillation.teacher_model.n_gpus_per_node="${TEACHER_NPUS_PER_NODE}" \
  distillation.teacher_model.nnodes="${NNODES}" \
  distillation.teacher_model.model_path="${TEACHER_MODEL}" \
  distillation.teacher_model.inference.name="${ROLLOUT_NAME}" \
  distillation.teacher_model.inference.tensor_model_parallel_size="${TEACHER_TP_SIZE}" \
  distillation.teacher_model.inference.gpu_memory_utilization=0.75 \
  distillation.teacher_model.inference.max_model_len="${MAX_NUM_TOKENS}" \
  distillation.teacher_model.inference.max_num_batched_tokens="${MAX_NUM_TOKENS}" \
  distillation.teacher_model.inference.max_num_seqs="${MAX_NUM_SEQS}" \
  distillation.teacher_model.inference.free_cache_engine=True \
  distillation.teacher_model.inference.enforce_eager=True \
  distillation.teacher_model.inference.enable_chunked_prefill=False \
  distillation.teacher_model.inference.enable_prefix_caching=False \
  distillation.teacher_model.inference.temperature=1.0 \
  reward.reward_model.enable=False \
  reward.reward_manager.name=naive \
  reward.custom_reward_function.path="${REWARD_FN}" \
  reward.custom_reward_function.name=compute_score \
  trainer.device=npu \
  trainer.use_legacy_worker_impl=disable \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.logger="${LOGGER}" \
  trainer.n_gpus_per_node="${STUDENT_NPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  trainer.balance_batch=False \
  trainer.val_before_train=False \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.total_epochs="${GLOBAL_EPOCHS}" \
  trainer.resume_mode="${RESUME_MODE}" \
  trainer.default_local_dir="${CKPTS_DIR}" \
  "$@" 2>&1 | tee "logs/${EXPERIMENT_NAME}_${start_time}.log"
