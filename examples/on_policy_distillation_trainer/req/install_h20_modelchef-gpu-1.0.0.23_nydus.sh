#!/usr/bin/env bash
# Install CUDA/H20 dependencies for the Qwen3.5 OPD VQA demo.
#
# Target stack verified against the current verl stable vLLM Dockerfile:
#   CUDA 12.9 wheel stack, torch 2.10.0, vLLM 0.18.x, transformers 5.3.0,
#   flash-attn 2.8.3 built locally for Hopper/H20 (SM 9.0).

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/../.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
INSTALL_BYTED_WANDB="${INSTALL_BYTED_WANDB:-1}"

TORCH_VERSION="${TORCH_VERSION:-2.10.0+cu129}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.25.0+cu129}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.10.0+cu129}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu129}"
VLLM_VERSION="${VLLM_VERSION:-0.18.1}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-5.3.0}"
FLASH_ATTN_VERSION="${FLASH_ATTN_VERSION:-2.8.3}"
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
MAX_JOBS="${MAX_JOBS:-32}"

REQ="${REQ:-${SCRIPT_DIR}/req/requirements_h20.txt}"

log() {
  printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

pip_install() {
  "${PYTHON_BIN}" -m pip install --user --break-system-packages "$@"
}

command -v "${PYTHON_BIN}" >/dev/null 2>&1 || die "Missing Python: ${PYTHON_BIN}"
[[ -f "${REQ}" ]] || die "Missing requirements file: ${REQ}"
[[ -d "${REPO_ROOT}/verl" ]] || die "REPO_ROOT does not look like a verl checkout: ${REPO_ROOT}"

cd "${REPO_ROOT}"

log "Upgrade pip/build tools"
pip_install --upgrade pip packaging setuptools wheel ninja

log "Install PyTorch CUDA stack"
pip_install --force-reinstall \
  "torch==${TORCH_VERSION}" \
  "torchvision==${TORCHVISION_VERSION}" \
  "torchaudio==${TORCHAUDIO_VERSION}" \
  --index-url "${TORCH_INDEX_URL}"

log "Install core model/runtime packages"
pip_install "vllm==${VLLM_VERSION}"
pip_install --no-deps "transformers==${TRANSFORMERS_VERSION}"

log "Install OPD H20 requirements"
pip_install -r "${REQ}"

if [[ "${INSTALL_BYTED_WANDB}" == "1" ]]; then
  log "Install ByteDance W&B adapter"
  "${PYTHON_BIN}" -m pip uninstall -y wandb byted-wandb || true
  pip_install --no-cache-dir --force-reinstall -U byted-wandb
else
  log "Skip ByteDance W&B adapter because INSTALL_BYTED_WANDB=${INSTALL_BYTED_WANDB}"
fi

log "Build/install flash-attn ${FLASH_ATTN_VERSION}"
FLASH_ATTENTION_FORCE_BUILD=TRUE \
MAX_JOBS="${MAX_JOBS}" \
TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST}" \
  pip_install --no-build-isolation --no-cache-dir -v "flash-attn==${FLASH_ATTN_VERSION}"

log "Install verl editable without dependency resolver changes"
pip_install --no-deps -v -e .

log "Verify installed stack"
"${PYTHON_BIN}" - <<'PY'
import importlib
import importlib.util
import os

import torch
import transformers
import vllm
import flash_attn
from flash_attn.bert_padding import index_first_axis, pad_input, rearrange, unpad_input

print("torch", torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())
print("transformers", transformers.__version__)
print("vllm", vllm.__version__)
print("flash_attn", flash_attn.__version__, flash_attn.__file__)
print("hf_qwen3_5", importlib.util.find_spec("transformers.models.qwen3_5"))
print("vllm_qwen3_5", importlib.util.find_spec("vllm.model_executor.models.qwen3_5"))

assert torch.cuda.is_available()
assert torch.cuda.device_count() > 0
assert importlib.util.find_spec("transformers.models.qwen3_5")
assert importlib.util.find_spec("vllm.model_executor.models.qwen3_5")

if os.environ.get("INSTALL_BYTED_WANDB", "1") == "1":
    backend = None
    for module_name in ("wandb", "byted_wandb"):
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        if hasattr(module, "init"):
            backend = module_name
            print("wandb_backend", module_name, getattr(module, "__file__", None))
            break
    assert backend is not None, "No W&B-compatible backend with init() found"

print("H20 OPD dependency verification passed")
PY

log "Done"
