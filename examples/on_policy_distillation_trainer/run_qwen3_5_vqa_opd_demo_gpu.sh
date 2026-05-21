#!/usr/bin/env bash
set -euo pipefail

# OPD/GKD launcher for prepared OCR-Doc VQA data on one 8x H20 GPU node.
#
# Expected data package:
#   /mnt/hdfs/yemingsi/data/vlms/ocr_doc_vqa_gkd_verl/train_files_demo.txt
#   /mnt/hdfs/yemingsi/data/vlms/ocr_doc_vqa_gkd_verl/val_files_demo.txt
#
# Default resource split on one 8-GPU node:
#   4 GPUs: student actor + rollout
#   4 GPUs: teacher vLLM pool
#
# Smoke test example:
#   TRAIN_MAX_SAMPLES=8 VAL_MAX_SAMPLES=2 TRAIN_PROMPT_BSZ=8 PPO_MINI_BSZ=8 \
#   SAVE_FREQ=-1 TEST_FREQ=-1 LOGGER="['console']" \
#   bash examples/on_policy_distillation_trainer/run_qwen3_5_opd_vqa_demo_gpu.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARN}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-0}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:256}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

read_path_manifest() {
  local manifest="$1"
  if [[ ! -f "${manifest}" ]]; then
    echo "Data manifest does not exist: ${manifest}" >&2
    exit 1
  fi

  local lines=()
  mapfile -t lines < <(
    sed \
      -e 's/#.*$//' \
      -e 's/^[[:space:]]*//' \
      -e 's/[[:space:]]*$//' \
      -e '/^$/d' \
      "${manifest}"
  )
  if (( ${#lines[@]} == 0 )); then
    echo "Data manifest is empty after removing blank/comment lines: ${manifest}" >&2
    exit 1
  fi
  if (( ${#lines[@]} == 1 )); then
    printf '%s' "${lines[0]}"
    return
  fi

  printf '['
  local sep=""
  local path
  for path in "${lines[@]}"; do
    if [[ "${path}" == *"'"* ]]; then
      echo "Manifest paths containing single quotes are not supported: ${path}" >&2
      exit 1
    fi
    printf "%s'%s'" "${sep}" "${path}"
    sep=", "
  done
  printf ']'
}

DATA_DIR="${DATA_DIR:-/mnt/hdfs/yemingsi/data/vlms/ocr_doc_vqa_gkd_verl}"
TRAIN_FILE="${TRAIN_FILE:-$(read_path_manifest "${DATA_DIR}/train_files_demo.txt")}"
VAL_FILE="${VAL_FILE:-$(read_path_manifest "${DATA_DIR}/val_files_demo.txt")}"

STUDENT_MODEL="${STUDENT_MODEL:-/mnt/bn/youxiang-lf/models/Qwen3.5-2B}"
TEACHER_MODEL="${TEACHER_MODEL:-/mnt/bn/youxiang-lf/models/Qwen3.5-2B}"
REWARD_FN="${REWARD_FN:-${REPO_ROOT}/examples/on_policy_distillation_trainer/zero_reward.py}"

check_model_ref() {
  local model_ref="$1"
  local label="$2"

  if [[ "${model_ref}" == /* ]]; then
    if [[ ! -d "${model_ref}" ]]; then
      echo "${label} points to an absolute path that does not exist on this node: ${model_ref}" >&2
      echo "Set ${label} to a mounted local model directory, or use a Hub repo id such as Qwen/Qwen3.5-2B." >&2
      exit 1
    fi
    if [[ ! -f "${model_ref}/config.json" ]]; then
      echo "${label} directory exists but does not contain config.json: ${model_ref}" >&2
      exit 1
    fi
    if [[ ! -f "${model_ref}/tokenizer.json" && ! -f "${model_ref}/tokenizer_config.json" ]]; then
      echo "${label} directory exists but does not look like a tokenizer directory: ${model_ref}" >&2
      exit 1
    fi
  fi
}

check_model_ref "${STUDENT_MODEL}" "STUDENT_MODEL"
check_model_ref "${TEACHER_MODEL}" "TEACHER_MODEL"
if [[ ! -f "${REWARD_FN}" ]]; then
  echo "REWARD_FN does not exist: ${REWARD_FN}" >&2
  exit 1
fi

PROJECT_NAME="${PROJECT_NAME:-qwen3_5_ocr_doc_vqa_opd}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_5_2b_from_9b_opd_h20}"
CKPTS_DIR="${CKPTS_DIR:-${REPO_ROOT}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"
export WANDB_DIR="${WANDB_DIR:-${CKPTS_DIR}/wandb}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_OFFICIAL="${WANDB_OFFICIAL:-0}"
export WANDB_PROJECT="${WANDB_PROJECT:-${PROJECT_NAME}}"
export WANDB_NAME="${WANDB_NAME:-${EXPERIMENT_NAME}}"
unset WANDB_API_KEY

NNODES="${NNODES:-1}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
STUDENT_GPUS_PER_NODE="${STUDENT_GPUS_PER_NODE:-4}"
TEACHER_GPUS_PER_NODE="${TEACHER_GPUS_PER_NODE:-4}"
if (( STUDENT_GPUS_PER_NODE + TEACHER_GPUS_PER_NODE > GPUS_PER_NODE )); then
  echo "student + teacher GPUs per node exceeds visible GPUs per node." >&2
  exit 1
fi

ROLLOUT_NAME="${ROLLOUT_NAME:-vllm}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
TEACHER_TP_SIZE="${TEACHER_TP_SIZE:-4}"
DISTILLATION_WORKERS="${DISTILLATION_WORKERS:-4}"
if (( ROLLOUT_TP_SIZE < 1 || TEACHER_TP_SIZE < 1 )); then
  echo "ROLLOUT_TP_SIZE and TEACHER_TP_SIZE must be positive." >&2
  exit 1
fi
if (( ROLLOUT_TP_SIZE > STUDENT_GPUS_PER_NODE )); then
  echo "ROLLOUT_TP_SIZE must be <= STUDENT_GPUS_PER_NODE." >&2
  exit 1
fi
if (( TEACHER_GPUS_PER_NODE % TEACHER_TP_SIZE != 0 )); then
  echo "TEACHER_GPUS_PER_NODE must be divisible by TEACHER_TP_SIZE for single-teacher OPD." >&2
  exit 1
fi

# OCR/document VQA has image-heavy prompts. Increase MAX_PROMPT_LENGTH if filtering drops too much data.
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
MAX_NUM_TOKENS="${MAX_NUM_TOKENS:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
UPDATE_WEIGHTS_BUCKET_MB="${UPDATE_WEIGHTS_BUCKET_MB:-1024}"

DEFAULT_TRAIN_PROMPT_BSZ="$((STUDENT_GPUS_PER_NODE * NNODES * 4))"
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
USE_FUSED_KERNELS="${USE_FUSED_KERNELS:-False}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-False}"
MM_PROCESSOR_CACHE_GB="${MM_PROCESSOR_CACHE_GB:-0}"
GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-3}"
SAVE_FREQ="${SAVE_FREQ:-500}"
TEST_FREQ="${TEST_FREQ:--1}"
LOGGER="${LOGGER:-['console','wandb']}"
RESUME_MODE="${RESUME_MODE:-auto}"

check_flash_attn_backend() {
  python3 - <<'PY'
import torch

try:
    import flash_attn
    from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input
except Exception as exc:
    raise SystemExit(
        "flash-attn is required for verl's CUDA padding/logprob path but is not importable.\n"
        "Install it against the already-installed torch/CUDA stack with:\n"
        "  ray stop -f\n"
        "  bash examples/on_policy_distillation_trainer/install_h20_deps.sh\n"
        "Or install only flash-attn manually:\n"
        "  python3 -m pip install --user --break-system-packages -U ninja packaging setuptools wheel\n"
        "  FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS=32 TORCH_CUDA_ARCH_LIST=\"9.0\" \\\n"
        "    python3 -m pip install --user --break-system-packages --no-build-isolation \\\n"
        "      --no-cache-dir -v \"flash-attn==2.8.3\"\n"
        f"Original import error: {exc!r}"
    )

print("torch:", torch.__version__, "cuda:", torch.version.cuda)
print("flash_attn:", getattr(flash_attn, "__version__", None), getattr(flash_attn, "__file__", None))
print("flash_attn.bert_padding import: ok")
PY
}

check_wandb_backend() {
  if [[ "${LOGGER}" != *wandb* ]]; then
    return
  fi

  python3 - <<'PY'
import importlib.metadata as metadata
import importlib
import os
import sys

dist_names = []
for dist in metadata.distributions():
    name = dist.metadata.get("Name", "")
    normalized = name.lower().replace("_", "-")
    if normalized in {"wandb", "byted-wandb"}:
        dist_names.append(f"{name}=={dist.version}")

print("wandb distributions:", ", ".join(sorted(dist_names)) or "none")
print("WANDB_OFFICIAL:", os.environ.get("WANDB_OFFICIAL"))

errors = []
backend = None
for module_name in ("wandb", "byted_wandb"):
    try:
        module = importlib.import_module(module_name)
    except Exception as exc:
        errors.append(f"{module_name}: import failed with {exc!r}")
        continue
    print(f"{module_name} module:", getattr(module, "__file__", None))
    print(f"{module_name} version:", getattr(module, "__version__", None))
    if hasattr(module, "init"):
        backend = module_name
        break
    errors.append(f"{module_name}: no init attribute")

if backend is None:
    raise SystemExit(
        "LOGGER includes wandb, but no W&B-compatible backend with an `init` attribute was found.\n"
        "This usually means official wandb and byted-wandb are mixed or partially uninstalled.\n"
        "Fix the exact Python used by training with:\n"
        "  ray stop -f\n"
        "  python3 -m pip uninstall -y wandb byted-wandb\n"
        "  python3 -m pip install --user --break-system-packages --force-reinstall -U byted-wandb\n"
        "  python3 - <<'PY'\n"
        "  import wandb\n"
        "  print(wandb.__file__)\n"
        "  print(hasattr(wandb, 'init'))\n"
        "  PY"
        f"\nImport details: {'; '.join(errors)}"
    )
print("selected wandb backend:", backend)
PY
}

check_flash_attn_backend
check_wandb_backend

mkdir -p "${CKPTS_DIR}" "${WANDB_DIR}" logs
start_time="$(date +%Y%m%d_%H%M%S)"

echo "DATA_DIR=${DATA_DIR}"
echo "TRAIN_FILE=${TRAIN_FILE}"
echo "VAL_FILE=${VAL_FILE}"
echo "STUDENT_MODEL=${STUDENT_MODEL}"
echo "TEACHER_MODEL=${TEACHER_MODEL}"
echo "NNODES=${NNODES}, visible GPUs/node=${GPUS_PER_NODE}, student GPUs/node=${STUDENT_GPUS_PER_NODE}, teacher GPUs/node=${TEACHER_GPUS_PER_NODE}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
echo "ACTOR_STRATEGY=${ACTOR_STRATEGY}, ROLLOUT_NAME=${ROLLOUT_NAME}"
echo "ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE}, TEACHER_TP_SIZE=${TEACHER_TP_SIZE}, DISTILLATION_WORKERS=${DISTILLATION_WORKERS}"
echo "MAX_NUM_TOKENS=${MAX_NUM_TOKENS}, MAX_NUM_SEQS=${MAX_NUM_SEQS}, UPDATE_WEIGHTS_BUCKET_MB=${UPDATE_WEIGHTS_BUCKET_MB}"
echo "ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION}, USE_FUSED_KERNELS=${USE_FUSED_KERNELS}, USE_REMOVE_PADDING=${USE_REMOVE_PADDING}"
echo "MM_PROCESSOR_CACHE_GB=${MM_PROCESSOR_CACHE_GB}"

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
  actor_rollout_ref.model.use_remove_padding="${USE_REMOVE_PADDING}" \
  actor_rollout_ref.model.enable_gradient_checkpointing=True \
  actor_rollout_ref.model.use_fused_kernels="${USE_FUSED_KERNELS}" \
  +actor_rollout_ref.model.override_config.attn_implementation="${ATTN_IMPLEMENTATION}" \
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
  actor_rollout_ref.rollout.agent.num_workers="${DISTILLATION_WORKERS}" \
  +actor_rollout_ref.rollout.engine_kwargs.vllm.mm_processor_cache_gb="${MM_PROCESSOR_CACHE_GB}" \
  actor_rollout_ref.rollout.checkpoint_engine.update_weights_bucket_megabytes="${UPDATE_WEIGHTS_BUCKET_MB}" \
  algorithm.adv_estimator=grpo \
  algorithm.use_kl_in_reward=False \
  distillation.enabled=True \
  distillation.n_gpus_per_node="${TEACHER_GPUS_PER_NODE}" \
  distillation.nnodes="${NNODES}" \
  distillation.distillation_loss.loss_mode="${DISTILLATION_LOSS_MODE}" \
  distillation.distillation_loss.topk="${DISTILLATION_TOPK}" \
  distillation.distillation_loss.loss_max_clamp=10.0 \
  distillation.distillation_loss.log_prob_min_clamp=-10.0 \
  distillation.distillation_loss.use_task_rewards=False \
  distillation.distillation_loss.use_policy_gradient="${DISTILLATION_USE_POLICY_GRADIENT}" \
  distillation.teacher_models.teacher_model.model_path="${TEACHER_MODEL}" \
  distillation.teacher_models.teacher_model.inference.name="${ROLLOUT_NAME}" \
  distillation.teacher_models.teacher_model.inference.tensor_model_parallel_size="${TEACHER_TP_SIZE}" \
  distillation.teacher_models.teacher_model.inference.gpu_memory_utilization=0.75 \
  distillation.teacher_models.teacher_model.inference.max_model_len="${MAX_NUM_TOKENS}" \
  distillation.teacher_models.teacher_model.inference.max_num_batched_tokens="${MAX_NUM_TOKENS}" \
  distillation.teacher_models.teacher_model.inference.max_num_seqs="${MAX_NUM_SEQS}" \
  distillation.teacher_models.teacher_model.inference.free_cache_engine=True \
  distillation.teacher_models.teacher_model.inference.enforce_eager=True \
  distillation.teacher_models.teacher_model.inference.enable_chunked_prefill=False \
  distillation.teacher_models.teacher_model.inference.enable_prefix_caching=False \
  +distillation.teacher_models.teacher_model.inference.engine_kwargs.vllm.mm_processor_cache_gb="${MM_PROCESSOR_CACHE_GB}" \
  distillation.teacher_models.teacher_model.inference.temperature=1.0 \
  reward.reward_model.enable=False \
  reward.reward_manager.name=naive \
  reward.custom_reward_function.path="${REWARD_FN}" \
  reward.custom_reward_function.name=compute_score \
  ++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_MODE="'${WANDB_MODE}'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_OFFICIAL="'${WANDB_OFFICIAL}'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_PROJECT="'${WANDB_PROJECT}'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_NAME="'${WANDB_NAME}'" \
  ++ray_kwargs.ray_init.runtime_env.env_vars.WANDB_DIR="'${WANDB_DIR}'" \
  trainer.device=cuda \
  trainer.project_name="${PROJECT_NAME}" \
  trainer.experiment_name="${EXPERIMENT_NAME}" \
  trainer.logger="${LOGGER}" \
  trainer.n_gpus_per_node="${STUDENT_GPUS_PER_NODE}" \
  trainer.nnodes="${NNODES}" \
  trainer.balance_batch=False \
  trainer.val_before_train=False \
  trainer.test_freq="${TEST_FREQ}" \
  trainer.save_freq="${SAVE_FREQ}" \
  trainer.total_epochs="${GLOBAL_EPOCHS}" \
  trainer.resume_mode="${RESUME_MODE}" \
  trainer.default_local_dir="${CKPTS_DIR}" \
  "$@" 2>&1 | tee "logs/${EXPERIMENT_NAME}_${start_time}.log"
