#!/usr/bin/env bash
set -euo pipefail

# Standalone OPD/GKD launcher for prepared OCR-Doc VQA data on Ascend 910B2C
# NPU nodes running the Merlin CANN 8.5.1 stack.
#
# Expected dependency stack:
#   Python >=3.10,<3.12, normally /usr/local/bin/python3 on Merlin
#   CANN 8.5.1
#   torch 2.9.0+cpu, torch-npu 2.9.0
#   triton 3.2.0, triton-ascend 3.2.0
#   vLLM 0.18.0, vLLM-Ascend 0.18.0rc1
#   transformers 5.3.0
#   tensordict 0.10.0, TransferQueue 0.1.6
#
# By default this script stops stale local Ray processes, then lets verl start
# a fresh local Ray instance. Set STOP_EXISTING_RAY=0 if you are deliberately
# attaching to an already-running Ray cluster.
#
# Smoke test:
#   PYTHON_BIN=/usr/local/bin/python3 \
#   TRAIN_MAX_SAMPLES=8 VAL_MAX_SAMPLES=2 TRAIN_PROMPT_BSZ=8 PPO_MINI_BSZ=8 \
#   SAVE_FREQ=-1 TEST_FREQ=-1 LOGGER="['console']" \
#   bash examples/on_policy_distillation_trainer/run_qwen3_5_opd_vqa_demo_npu_cann_8.5.1.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${REPO_ROOT}"

EXPECTED_CANN_VERSION="${EXPECTED_CANN_VERSION:-8.5.1}"
EXPECTED_TORCH_NPU_VERSION="${EXPECTED_TORCH_NPU_VERSION:-2.9.0}"
EXPECTED_TRITON_ASCEND_VERSION="${EXPECTED_TRITON_ASCEND_VERSION:-3.2.0}"
EXPECTED_VLLM_ASCEND_VERSION="${EXPECTED_VLLM_ASCEND_VERSION:-0.18.0rc1}"
EXPECTED_TRANSFORMERS_VERSION="${EXPECTED_TRANSFORMERS_VERSION:-5.3.0}"
EXPECTED_TENSORDICT_VERSION="${EXPECTED_TENSORDICT_VERSION:-0.10.0}"
EXPECTED_TRANSFERQUEUE_VERSION="${EXPECTED_TRANSFERQUEUE_VERSION:-0.1.6}"
EXPECTED_RAY_VERSION="${EXPECTED_RAY_VERSION:-2.10.0.73}"
STOP_EXISTING_RAY="${STOP_EXISTING_RAY:-1}"
RAY_WORKER_GROUP_MASTER_PORT_RANGE_START="${RAY_WORKER_GROUP_MASTER_PORT_RANGE_START:-43000}"
RAY_WORKER_GROUP_MASTER_PORT_RANGE_END="${RAY_WORKER_GROUP_MASTER_PORT_RANGE_END:-44000}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
  if [[ -x "/usr/local/bin/python3" ]]; then
    PYTHON_BIN="/usr/local/bin/python3"
  elif [[ -x "${HOME}/.local/bin/python3.11" ]]; then
    PYTHON_BIN="${HOME}/.local/bin/python3.11"
  elif command -v python3.11 >/dev/null 2>&1; then
    PYTHON_BIN="python3.11"
  else
    PYTHON_BIN="python3"
  fi
fi
export PYTHON_BIN

source_ascend_env() {
  set +u
  for env_file in \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
    /usr/local/Ascend/cann-8.5.1/set_env.sh \
    /usr/local/Ascend/cann/set_env.sh \
    /usr/local/Ascend/nnal/atb/set_env.sh; do
    if [[ -f "${env_file}" ]]; then
      source "${env_file}"
    fi
  done
  set -u
}

find_cann_info() {
  local candidates=()
  if [[ -n "${ASCEND_HOME_PATH:-}" ]]; then
    candidates+=("${ASCEND_HOME_PATH}/x86_64-linux/ascend_toolkit_install.info")
  fi
  if [[ -n "${ASCEND_TOOLKIT_HOME:-}" ]]; then
    candidates+=("${ASCEND_TOOLKIT_HOME}/x86_64-linux/ascend_toolkit_install.info")
  fi
  candidates+=(
    /usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info
    /usr/local/Ascend/cann-8.5.1/x86_64-linux/ascend_toolkit_install.info
    /usr/local/Ascend/cann/x86_64-linux/ascend_toolkit_install.info
  )

  local info_file
  for info_file in "${candidates[@]}"; do
    if [[ -f "${info_file}" ]]; then
      printf '%s\n' "${info_file}"
      return 0
    fi
  done
  return 1
}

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

check_model_ref() {
  local model_ref="$1"
  local label="$2"

  if [[ "${model_ref}" == /* ]]; then
    if [[ ! -d "${model_ref}" ]]; then
      echo "${label} does not exist on this node: ${model_ref}" >&2
      exit 1
    fi
    if [[ ! -f "${model_ref}/config.json" ]]; then
      echo "${label} exists but has no config.json: ${model_ref}" >&2
      exit 1
    fi
    if [[ ! -f "${model_ref}/tokenizer.json" && ! -f "${model_ref}/tokenizer_config.json" ]]; then
      echo "${label} exists but does not look like a tokenizer directory: ${model_ref}" >&2
      exit 1
    fi
  fi
}

check_cann_version() {
  local cann_info
  cann_info="$(find_cann_info || true)"
  if [[ -z "${cann_info}" ]]; then
    echo "Cannot find Ascend CANN install info." >&2
    exit 1
  fi

  echo "CANN install info: ${cann_info}"
  grep -E '^(package_name|version|path)=' "${cann_info}" || true
  grep -Fqx "version=${EXPECTED_CANN_VERSION}" "${cann_info}" || {
    echo "This launcher targets CANN ${EXPECTED_CANN_VERSION}. Found: $(grep -E '^version=' "${cann_info}" || true)" >&2
    exit 1
  }
}

check_python_stack() {
  "${PYTHON_BIN}" - <<PY
import importlib
import importlib.metadata as metadata
import importlib.util
import sys

if not ((3, 10) <= sys.version_info[:2] < (3, 12)):
    raise SystemExit(
        f"Need Python >=3.10,<3.12 for vLLM-Ascend 0.18, got {sys.executable} {sys.version}"
    )

import ray
import torch
import torch_npu
import transformers
import triton
import vllm
import vllm_ascend

try:
    bytedray_version = metadata.version("bytedray")
except metadata.PackageNotFoundError:
    bytedray_version = None

versions = {
    "torch": torch.__version__,
    "torch-npu": torch_npu.__version__,
    "triton": triton.__version__,
    "triton-ascend": metadata.version("triton-ascend"),
    "transformers": transformers.__version__,
    "vllm": vllm.__version__,
    "vllm-ascend": metadata.version("vllm-ascend"),
    "ray": ray.__version__,
    "bytedray": bytedray_version,
    "tensordict": metadata.version("tensordict"),
    "TransferQueue": metadata.version("TransferQueue"),
}
for name, version in versions.items():
    print(f"{name}: {version}")

assert versions["torch"].startswith("2.9.0"), versions
assert versions["torch-npu"] == "${EXPECTED_TORCH_NPU_VERSION}", versions
assert versions["triton"] == "3.2.0", versions
assert versions["triton-ascend"] == "${EXPECTED_TRITON_ASCEND_VERSION}", versions
assert versions["vllm"].startswith("0.18.0"), versions
assert versions["vllm-ascend"] == "${EXPECTED_VLLM_ASCEND_VERSION}", versions
assert versions["transformers"] == "${EXPECTED_TRANSFORMERS_VERSION}", versions
assert versions["tensordict"] == "${EXPECTED_TENSORDICT_VERSION}", versions
assert versions["TransferQueue"] == "${EXPECTED_TRANSFERQUEUE_VERSION}", versions
if versions["ray"] != "${EXPECTED_RAY_VERSION}" or versions["bytedray"] != "${EXPECTED_RAY_VERSION}":
    raise SystemExit(
        "Merlin Ray stack mismatch. Expected ray/bytedray ${EXPECTED_RAY_VERSION}, "
        f"got ray={versions['ray']} bytedray={versions['bytedray']}.\n"
        "Repair with:\n"
        f"  {sys.executable} -m pip uninstall --break-system-packages -y ray bytedray\n"
        f"  {sys.executable} -m pip install --user --break-system-packages --force-reinstall "
        "bytedray==${EXPECTED_RAY_VERSION}"
    )
assert torch.npu.is_available(), "torch.npu is not available"
assert torch.npu.device_count() > 0, "No visible NPU devices"

torch.npu.set_device(0)
zero = torch.zeros(1, device="npu")
torch.npu.synchronize()
print("npu_zero_smoke:", zero.cpu().tolist())

assert importlib.util.find_spec("transformers.models.qwen3_5"), "Transformers Qwen3.5 module not found"
if __import__("os").environ.get("CHECK_QWEN35_VLLM_IMPORT", "1") == "1":
    importlib.import_module("vllm.model_executor.models.qwen3_5")
    print("vllm.model_executor.models.qwen3_5 import: ok")
PY
}

cleanup_existing_ray() {
  if [[ "${STOP_EXISTING_RAY}" != "1" ]]; then
    echo "Skipping Ray cleanup because STOP_EXISTING_RAY=${STOP_EXISTING_RAY}"
    return
  fi

  if command -v ray >/dev/null 2>&1; then
    echo "Stopping existing local Ray processes before launch..."
    ray stop --force || true
  else
    echo "ray CLI is not on PATH; skipping local Ray cleanup."
  fi
}

check_wandb_backend() {
  if [[ "${LOGGER}" != *wandb* ]]; then
    return
  fi

  if [[ "${WANDB_OFFICIAL}" != "0" ]]; then
    echo "LOGGER includes wandb, but WANDB_OFFICIAL=${WANDB_OFFICIAL}. Set WANDB_OFFICIAL=0 for ByteDance W&B." >&2
    exit 1
  fi

  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    echo "WANDB_API_KEY is set. This platform uses ByteDance W&B; unset WANDB_API_KEY." >&2
    exit 1
  fi

  "${PYTHON_BIN}" - <<'PY'
import importlib
import importlib.metadata as metadata
import os
import sys

dist_versions = {}
for dist in metadata.distributions():
    name = dist.metadata.get("Name", "")
    normalized = name.lower().replace("_", "-")
    if normalized in {"wandb", "byted-wandb"}:
        dist_versions[normalized] = dist.version

print("wandb distributions:", dist_versions or "none")
if "wandb" in dist_versions:
    raise SystemExit(
        "Official wandb is installed. This Merlin job must use byted-wandb only.\n"
        f"Fix with:\n"
        f"  {sys.executable} -m pip uninstall -y wandb byted-wandb\n"
        f"  {sys.executable} -m pip install --user --break-system-packages --force-reinstall -U byted-wandb"
    )
if "byted-wandb" not in dist_versions:
    raise SystemExit(
        "byted-wandb is not installed.\n"
        f"Fix with:\n"
        f"  {sys.executable} -m pip uninstall -y wandb byted-wandb\n"
        f"  {sys.executable} -m pip install --user --break-system-packages --force-reinstall -U byted-wandb"
    )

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
        "No W&B-compatible backend with init() was found. This usually means a mixed or partial "
        "wandb/byted-wandb install.\n"
        f"Fix with:\n"
        f"  {sys.executable} -m pip uninstall -y wandb byted-wandb\n"
        f"  {sys.executable} -m pip install --user --break-system-packages --force-reinstall -U byted-wandb\n"
        f"Import details: {'; '.join(errors)}"
    )

required_env = {
    "WANDB_MODE": "online",
    "WANDB_OFFICIAL": "0",
    "WANDB_PROJECT": None,
    "WANDB_NAME": None,
    "WANDB_DIR": None,
}
for key, expected in required_env.items():
    value = os.environ.get(key)
    print(f"{key}={value!r}")
    if not isinstance(value, str) or value == "":
        raise SystemExit(f"{key} must be a non-empty string before Ray starts.")
    if expected is not None and value != expected:
        raise SystemExit(f"{key} must be {expected!r}, got {value!r}.")
if os.environ.get("WANDB_API_KEY"):
    raise SystemExit("WANDB_API_KEY must be unset for ByteDance W&B.")

print("selected wandb backend:", backend)
PY
}

source_ascend_env
check_cann_version

export PYTHONUNBUFFERED="${PYTHONUNBUFFERED:-1}"
export HYDRA_FULL_ERROR="${HYDRA_FULL_ERROR:-1}"
export RAY_DEDUP_LOGS="${RAY_DEDUP_LOGS:-0}"
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES="${RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES:-1}"
export TASK_QUEUE_ENABLE="${TASK_QUEUE_ENABLE:-1}"
export CPU_AFFINITY_CONF="${CPU_AFFINITY_CONF:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-3600}"
export HCCL_EXEC_TIMEOUT="${HCCL_EXEC_TIMEOUT:-3600}"
export HCCL_ASYNC_ERROR_HANDLING="${HCCL_ASYNC_ERROR_HANDLING:-0}"
export HCCL_HOST_SOCKET_PORT_RANGE="${HCCL_HOST_SOCKET_PORT_RANGE:-60000-60050}"
export HCCL_NPU_SOCKET_PORT_RANGE="${HCCL_NPU_SOCKET_PORT_RANGE:-61000-61050}"
if [[ "${USE_HCCL_AIV:-0}" == "1" ]]; then
  export HCCL_OP_EXPANSION_MODE="${HCCL_OP_EXPANSION_MODE:-AIV}"
fi
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15}"
export ASCEND_VISIBLE_DEVICES="${ASCEND_VISIBLE_DEVICES:-${ASCEND_RT_VISIBLE_DEVICES}}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-true}"
export VLLM_LOGGING_LEVEL="${VLLM_LOGGING_LEVEL:-WARN}"
export VLLM_DISABLE_COMPILE_CACHE="${VLLM_DISABLE_COMPILE_CACHE:-1}"
export VLLM_USE_V1="${VLLM_USE_V1:-1}"
export PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="${PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION:-python}"
if [[ "${PYTORCH_NPU_ALLOC_CONF:-}" == *"expandable_segments:True"* ]]; then
  echo "Unsetting PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF}; vLLM-Ascend CaMemAllocator is incompatible with expandable_segments."
  unset PYTORCH_NPU_ALLOC_CONF
fi
export VERL_VLLM_SHM_TRANSFER_CHUNK_MB="${VERL_VLLM_SHM_TRANSFER_CHUNK_MB:-64}"

DATA_DIR="${DATA_DIR:-/mnt/hdfs/yemingsi/data/vlms/ocr_doc_vqa_gkd_verl}"
TRAIN_MANIFEST="${TRAIN_MANIFEST:-${DATA_DIR}/train_files_demo.txt}"
VAL_MANIFEST="${VAL_MANIFEST:-${DATA_DIR}/val_files_demo.txt}"
TRAIN_FILE="${TRAIN_FILE:-$(read_path_manifest "${TRAIN_MANIFEST}")}"
VAL_FILE="${VAL_FILE:-$(read_path_manifest "${VAL_MANIFEST}")}"

STUDENT_MODEL="${STUDENT_MODEL:-/mnt/bn/youxiang-hl/models_gen/Qwen3.5-2B}"
TEACHER_MODEL="${TEACHER_MODEL:-/mnt/bn/youxiang-hl/models_gen/Qwen3.5-2B}"
REWARD_FN="${REWARD_FN:-${REPO_ROOT}/examples/on_policy_distillation_trainer/zero_reward.py}"

CHECK_MODEL_PATHS="${CHECK_MODEL_PATHS:-1}"
if [[ "${CHECK_MODEL_PATHS}" == "1" ]]; then
  check_model_ref "${STUDENT_MODEL}" "STUDENT_MODEL"
  check_model_ref "${TEACHER_MODEL}" "TEACHER_MODEL"
fi
if [[ ! -f "${REWARD_FN}" ]]; then
  echo "REWARD_FN does not exist: ${REWARD_FN}" >&2
  exit 1
fi

CHECK_DEPS="${CHECK_DEPS:-1}"
if [[ "${CHECK_DEPS}" == "1" ]]; then
  check_python_stack
fi

PROJECT_NAME="${PROJECT_NAME:-qwen3_5_ocr_doc_vqa_opd}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-qwen3_5_2b_from_9b_opd_npu_cann_851}"
CKPTS_DIR="${CKPTS_DIR:-${REPO_ROOT}/checkpoints/${PROJECT_NAME}/${EXPERIMENT_NAME}}"
export WANDB_DIR="${WANDB_DIR:-${CKPTS_DIR}/wandb}"
export WANDB_MODE="${WANDB_MODE:-online}"
export WANDB_OFFICIAL="${WANDB_OFFICIAL:-0}"
export WANDB_PROJECT="${WANDB_PROJECT:-${PROJECT_NAME}}"
export WANDB_NAME="${WANDB_NAME:-${EXPERIMENT_NAME}}"
unset WANDB_API_KEY
LOGGER="${LOGGER:-['console','wandb']}"

check_wandb_backend
cleanup_existing_ray

NNODES="${NNODES:-1}"
NPUS_PER_NODE="${NPUS_PER_NODE:-16}"
STUDENT_NPUS_PER_NODE="${STUDENT_NPUS_PER_NODE:-8}"
TEACHER_NPUS_PER_NODE="${TEACHER_NPUS_PER_NODE:-8}"
if (( STUDENT_NPUS_PER_NODE + TEACHER_NPUS_PER_NODE > NPUS_PER_NODE )); then
  echo "student + teacher NPUs per node exceeds visible NPUs per node." >&2
  exit 1
fi

ROLLOUT_NAME="${ROLLOUT_NAME:-vllm}"
ROLLOUT_TP_SIZE="${ROLLOUT_TP_SIZE:-1}"
ROLLOUT_CALCULATE_LOG_PROBS="${ROLLOUT_CALCULATE_LOG_PROBS:-True}"
ROLLOUT_CORRECTION_BYPASS_MODE="${ROLLOUT_CORRECTION_BYPASS_MODE:-True}"
ROLLOUT_CORRECTION_LOSS_TYPE="${ROLLOUT_CORRECTION_LOSS_TYPE:-ppo_clip}"
TEACHER_TP_SIZE="${TEACHER_TP_SIZE:-4}"
DISTILLATION_WORKERS="${DISTILLATION_WORKERS:-8}"
if (( ROLLOUT_TP_SIZE < 1 || TEACHER_TP_SIZE < 1 )); then
  echo "ROLLOUT_TP_SIZE and TEACHER_TP_SIZE must be positive." >&2
  exit 1
fi
if (( ROLLOUT_TP_SIZE > STUDENT_NPUS_PER_NODE )); then
  echo "ROLLOUT_TP_SIZE must be <= STUDENT_NPUS_PER_NODE." >&2
  exit 1
fi
if (( TEACHER_NPUS_PER_NODE % TEACHER_TP_SIZE != 0 )); then
  echo "TEACHER_NPUS_PER_NODE must be divisible by TEACHER_TP_SIZE." >&2
  exit 1
fi

MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-512}"
MAX_NUM_TOKENS="${MAX_NUM_TOKENS:-$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH + 1))}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
UPDATE_WEIGHTS_BUCKET_MB="${UPDATE_WEIGHTS_BUCKET_MB:-1024}"
MM_PROCESSOR_CACHE_GB="${MM_PROCESSOR_CACHE_GB:-0}"

DEFAULT_TRAIN_PROMPT_BSZ="$((STUDENT_NPUS_PER_NODE * NNODES * 4))"
TRAIN_PROMPT_BSZ="${TRAIN_PROMPT_BSZ:-${DEFAULT_TRAIN_PROMPT_BSZ}}"
PPO_MINI_BSZ="${PPO_MINI_BSZ:-${TRAIN_PROMPT_BSZ}}"
VAL_BATCH_SIZE="${VAL_BATCH_SIZE:-32}"
TRAIN_MAX_SAMPLES="${TRAIN_MAX_SAMPLES:--1}"
VAL_MAX_SAMPLES="${VAL_MAX_SAMPLES:--1}"
FILTER_OVERLONG_PROMPTS="${FILTER_OVERLONG_PROMPTS:-True}"
FILTER_WORKERS="${FILTER_WORKERS:-32}"

# OPD default: token-level sampled KL estimator as a policy-gradient signal.
# For direct supervised GKD instead:
#   DISTILLATION_LOSS_MODE=forward_kl_topk DISTILLATION_USE_POLICY_GRADIENT=False
DISTILLATION_LOSS_MODE="${DISTILLATION_LOSS_MODE:-k1}"
DISTILLATION_USE_POLICY_GRADIENT="${DISTILLATION_USE_POLICY_GRADIENT:-True}"
DISTILLATION_TOPK="${DISTILLATION_TOPK:-64}"

LR="${LR:-1e-6}"
ACTOR_STRATEGY="${ACTOR_STRATEGY:-fsdp}"
USE_REMOVE_PADDING="${USE_REMOVE_PADDING:-True}"
USE_FUSED_KERNELS="${USE_FUSED_KERNELS:-False}"
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-sdpa}"
GLOBAL_EPOCHS="${GLOBAL_EPOCHS:-3}"
SAVE_FREQ="${SAVE_FREQ:-500}"
TEST_FREQ="${TEST_FREQ:--1}"
RESUME_MODE="${RESUME_MODE:-auto}"
TRAINER_MODULE="${TRAINER_MODULE:-verl.trainer.main_ppo}"

mkdir -p "${CKPTS_DIR}" "${WANDB_DIR}" logs
start_time="$(date +%Y%m%d_%H%M%S)"

echo "PYTHON_BIN=${PYTHON_BIN}"
echo "DATA_DIR=${DATA_DIR}"
echo "TRAIN_FILE=${TRAIN_FILE}"
echo "VAL_FILE=${VAL_FILE}"
echo "STUDENT_MODEL=${STUDENT_MODEL}"
echo "TEACHER_MODEL=${TEACHER_MODEL}"
echo "NNODES=${NNODES}, visible NPUs/node=${NPUS_PER_NODE}, student NPUs/node=${STUDENT_NPUS_PER_NODE}, teacher NPUs/node=${TEACHER_NPUS_PER_NODE}"
echo "ASCEND_RT_VISIBLE_DEVICES=${ASCEND_RT_VISIBLE_DEVICES}"
echo "ASCEND_VISIBLE_DEVICES=${ASCEND_VISIBLE_DEVICES}"
echo "ACTOR_STRATEGY=${ACTOR_STRATEGY}, ROLLOUT_NAME=${ROLLOUT_NAME}"
echo "ROLLOUT_TP_SIZE=${ROLLOUT_TP_SIZE}, TEACHER_TP_SIZE=${TEACHER_TP_SIZE}, DISTILLATION_WORKERS=${DISTILLATION_WORKERS}"
echo "ROLLOUT_CALCULATE_LOG_PROBS=${ROLLOUT_CALCULATE_LOG_PROBS}, ROLLOUT_CORRECTION_BYPASS_MODE=${ROLLOUT_CORRECTION_BYPASS_MODE}, ROLLOUT_CORRECTION_LOSS_TYPE=${ROLLOUT_CORRECTION_LOSS_TYPE}"
echo "MAX_NUM_TOKENS=${MAX_NUM_TOKENS}, MAX_NUM_SEQS=${MAX_NUM_SEQS}, UPDATE_WEIGHTS_BUCKET_MB=${UPDATE_WEIGHTS_BUCKET_MB}"
echo "USE_REMOVE_PADDING=${USE_REMOVE_PADDING}, ATTN_IMPLEMENTATION=${ATTN_IMPLEMENTATION}, MM_PROCESSOR_CACHE_GB=${MM_PROCESSOR_CACHE_GB}"
echo "TRAINER_MODULE=${TRAINER_MODULE}"
echo "PYTORCH_NPU_ALLOC_CONF=${PYTORCH_NPU_ALLOC_CONF:-<unset>}"
echo "STOP_EXISTING_RAY=${STOP_EXISTING_RAY}, RAY_WORKER_GROUP_MASTER_PORT_RANGE=[${RAY_WORKER_GROUP_MASTER_PORT_RANGE_START},${RAY_WORKER_GROUP_MASTER_PORT_RANGE_END})"

"${PYTHON_BIN}" -m "${TRAINER_MODULE}" \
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
  actor_rollout_ref.rollout.calculate_log_probs="${ROLLOUT_CALCULATE_LOG_PROBS}" \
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
  algorithm.rollout_correction.bypass_mode="${ROLLOUT_CORRECTION_BYPASS_MODE}" \
  algorithm.rollout_correction.loss_type="${ROLLOUT_CORRECTION_LOSS_TYPE}" \
  distillation.enabled=True \
  distillation.n_gpus_per_node="${TEACHER_NPUS_PER_NODE}" \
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
  ++ray_kwargs.ray_init.include_dashboard=False \
  ++trainer.ray_worker_group_master_port_range="[${RAY_WORKER_GROUP_MASTER_PORT_RANGE_START},${RAY_WORKER_GROUP_MASTER_PORT_RANGE_END}]" \
  trainer.device=npu \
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
