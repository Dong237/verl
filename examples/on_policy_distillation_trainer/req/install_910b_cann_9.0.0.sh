#!/usr/bin/env bash
# Fresh-server install for OPD + Qwen3.5 on Ascend 910B2C with CANN 9.0.0.
#
# No virtualenv. No Python auto-install. Pick the interpreter explicitly:
#   PYTHON_BIN=/home/tiger/.local/bin/python3.11 \
#     bash examples/on_policy_distillation_trainer/req/install_910b.sh
#
# Evidence:
# - vLLM-Ascend version policy: Python >=3.10,<3.12
#   https://docs.vllm.ai/projects/ascend/zh-cn/latest/community/versioning_policy.html
# - vLLM-Ascend 0.18 CANN 9.0.0 note: torch_npu 2.9.0.post2 + triton-ascend 3.2.1
#   https://docs.vllm.ai/projects/ascend/zh-cn/v0.18.0/user_guide/release_notes.html
# - Huawei Ascend wheel indexes for CANN installs:
#   https://ascend.github.io/docs/sources/_generated/sources/vllm-ascend/installation.html
#
# Expected pip metadata conflicts after this script:
# - vllm-ascend declares torch-npu==2.9.0 and triton-ascend==3.2.0,
#   but CANN 9.0.0 needs torch-npu==2.9.0.post2 and triton-ascend==3.2.1.
# - vllm declares torch/torchvision/torchaudio 2.10.x and transformers<5,
#   but this Qwen3.5 OPD stack pins torch 2.9.0 and transformers 5.3.0.
# The script makes pip resolve dependencies first, then force-restores the
# working CANN 9.0.0/Qwen3.5 pins and verifies imports plus exact versions.
#
# Intentionally not using requirements-npu.txt here: it pins TransferQueue==0.1.7
# and triton-ascend==3.2.0, but this target server needs TransferQueue==0.1.6
# and triton-ascend==3.2.1.

set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(pwd)}"
PYTHON_BIN="${PYTHON_BIN:-python}"
INSTALL_SCOPE="${INSTALL_SCOPE:-user}"  # user or system
DEEP_VERIFY="${DEEP_VERIFY:-0}"

TORCH_VERSION="${TORCH_VERSION:-2.9.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.24.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.9.0}"
TORCH_NPU_VERSION="${TORCH_NPU_VERSION:-2.9.0.post2}"
TRITON_ASCEND_VERSION="${TRITON_ASCEND_VERSION:-3.2.1}"
VLLM_VERSION="${VLLM_VERSION:-0.18.0}"
VLLM_ASCEND_VERSION="${VLLM_ASCEND_VERSION:-0.18.0}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-5.3.0}"
TRANSFERQUEUE_VERSION="${TRANSFERQUEUE_VERSION:-0.1.6}"

ASCEND_PYPI_URL="${ASCEND_PYPI_URL:-https://mirrors.huaweicloud.com/ascend/repos/pypi}"
ASCEND_VARIANT_URL="${ASCEND_VARIANT_URL:-https://mirrors.huaweicloud.com/ascend/repos/pypi/variant}"
TORCH_CPU_INDEX_URL="${TORCH_CPU_INDEX_URL:-https://download.pytorch.org/whl/cpu}"

log() {
  printf '\n[%s] %s\n' "$(date '+%F %T')" "$*"
}

die() {
  echo "ERROR: $*" >&2
  exit 1
}

need() {
  command -v "$1" >/dev/null 2>&1 || die "Missing command: $1"
}

pip_install() {
  "$PYTHON_BIN" -m pip install "${PIP_FLAGS[@]}" "$@"
}

pip_uninstall() {
  "$PYTHON_BIN" -m pip uninstall --break-system-packages -y "$@" || true
}

source_ascend_env() {
  set +u
  for env_file in \
    /usr/local/Ascend/ascend-toolkit/set_env.sh \
    /usr/local/Ascend/ascend-toolkit/latest/set_env.sh \
    /usr/local/Ascend/cann-9.0.0/set_env.sh \
    /usr/local/Ascend/nnal/atb/set_env.sh; do
    if [ -f "$env_file" ]; then
      log "Sourcing $env_file"
      source "$env_file"
    fi
  done
  set -u
}

find_cann_info() {
  for info_file in \
    /usr/local/Ascend/ascend-toolkit/latest/x86_64-linux/ascend_toolkit_install.info \
    /usr/local/Ascend/cann-9.0.0/x86_64-linux/ascend_toolkit_install.info; do
    if [ -f "$info_file" ]; then
      printf '%s\n' "$info_file"
      return 0
    fi
  done
  return 1
}

case "$INSTALL_SCOPE" in
  user)
    PIP_FLAGS=(--user --break-system-packages)
    export PATH="$HOME/.local/bin:$PATH"
    ;;
  system)
    PIP_FLAGS=(--break-system-packages)
    ;;
  *)
    die "INSTALL_SCOPE must be user or system, got: $INSTALL_SCOPE"
    ;;
esac
export PIP_BREAK_SYSTEM_PACKAGES=1

[ -z "${VIRTUAL_ENV:-}" ] || die "A virtualenv is active. Deactivate it first; this script installs without venv."
need "$PYTHON_BIN"
need g++
[ -d "$REPO_ROOT/verl" ] || die "REPO_ROOT is not a verl checkout: $REPO_ROOT"

log "Python preflight"
"$PYTHON_BIN" - <<'PY'
import sys

print("python:", sys.executable)
print("version:", sys.version)
if not ((3, 10) <= sys.version_info[:2] < (3, 12)):
    raise SystemExit(
        "Selected Python is not supported by vLLM-Ascend 0.18.0. "
        "Use Python >=3.10,<3.12, normally Python 3.11."
    )
PY
"$PYTHON_BIN" -m pip --version

source_ascend_env

CANN_INFO="$(find_cann_info || true)"
[ -n "$CANN_INFO" ] || die "Cannot find Ascend CANN install info."
log "CANN version"
grep -E '^(package_name|version|path)=' "$CANN_INFO" || true
grep -q '^version=9\.0\.0$' "$CANN_INFO" || die "This script targets CANN 9.0.0 only."

if command -v npu-smi >/dev/null 2>&1; then
  log "NPU inventory"
  npu-smi info
fi

log "Upgrade pip/build tools"
pip_install --upgrade pip setuptools wheel packaging cmake ninja pybind11 cython setuptools-scm

log "Remove old conflicting packages"
pip_uninstall \
  torch-npu torch_npu torch torchvision torchaudio \
  triton triton-ascend vllm vllm-ascend transformers TransferQueue

log "Install torch ${TORCH_VERSION}+cpu and torch-npu ${TORCH_NPU_VERSION}"
pip_install \
  "numpy==1.26.4" \
  "typing-extensions>=4.10.0" \
  filelock fsspec jinja2 networkx "sympy>=1.13.3" pillow \
  attrs==24.2.0 decorator==5.1.1 psutil==6.0.0 scipy==1.13.1 pyyaml
pip_install --no-deps --index-url "$TORCH_CPU_INDEX_URL" \
  "torch==${TORCH_VERSION}+cpu" \
  "torchvision==${TORCHVISION_VERSION}+cpu" \
  "torchaudio==${TORCHAUDIO_VERSION}+cpu"
pip_install --no-deps "torch-npu==${TORCH_NPU_VERSION}"

log "Install triton-ascend ${TRITON_ASCEND_VERSION} from Huawei Ascend indexes"
pip_install \
  --extra-index-url "$ASCEND_PYPI_URL" \
  --extra-index-url "$ASCEND_VARIANT_URL" \
  "triton-ascend==${TRITON_ASCEND_VERSION}"

log "Install vLLM ${VLLM_VERSION}, Transformers ${TRANSFORMERS_VERSION}, vLLM-Ascend ${VLLM_ASCEND_VERSION}"
pip_install "vllm==${VLLM_VERSION}"
pip_install --no-deps "transformers==${TRANSFORMERS_VERSION}"
pip_install --no-deps --no-build-isolation "vllm-ascend==${VLLM_ASCEND_VERSION}"

log "Install verl/OPD runtime packages"
pip_install \
  accelerate codetiming datasets dill hydra-core pandas peft "pyarrow>=19.0.0" \
  pylatexenc "ray[default]>=2.41.0" \
  "tensordict>=0.8.0,<=0.10.0,!=0.9.0" torchdata packaging tensorboard \
  qwen-vl-utils mathruler math-verify hf-transfer "TransferQueue==${TRANSFERQUEUE_VERSION}" \
  "fastapi<0.124.0" "opencv-python-headless<=4.11.0.86" pandas-stubs quart \
  arctic-inference==0.1.1 memcache_hybrid==1.0.4 memfabric_hybrid==1.0.8 \
  wandb

log "Restore the final CANN 9.0.0 pins after pip dependency resolution"
pip_install --force-reinstall --no-deps --index-url "$TORCH_CPU_INDEX_URL" \
  "torch==${TORCH_VERSION}+cpu" \
  "torchvision==${TORCHVISION_VERSION}+cpu" \
  "torchaudio==${TORCHAUDIO_VERSION}+cpu"
pip_install --force-reinstall --no-deps "torch-npu==${TORCH_NPU_VERSION}"
pip_install --force-reinstall \
  --extra-index-url "$ASCEND_PYPI_URL" \
  --extra-index-url "$ASCEND_VARIANT_URL" \
  "triton-ascend==${TRITON_ASCEND_VERSION}"
pip_install --force-reinstall --no-deps "numpy==1.26.4"
pip_install --force-reinstall --no-deps "transformers==${TRANSFORMERS_VERSION}"

log "Install verl editable without letting pip change the pinned stack"
pip_install --no-deps -v -e "$REPO_ROOT"

log "Verify"
"$PYTHON_BIN" - <<'PY'
import os
from importlib import metadata
import importlib
import importlib.util

import torch
import torch_npu
import transformers
import vllm
import vllm_ascend
import ray
import verl
import triton

triton_ascend_version = metadata.version("triton-ascend")
vllm_ascend_version = metadata.version("vllm-ascend")

print("torch:", torch.__version__)
print("torch-npu:", torch_npu.__version__)
print("triton:", triton.__version__)
print("triton-ascend:", triton_ascend_version)
print("transformers:", transformers.__version__)
print("vllm:", vllm.__version__)
print("vllm-ascend:", vllm_ascend_version)
print("ray:", ray.__version__)
print("verl:", getattr(verl, "__version__", "import ok"))
print("npu_available:", torch.npu.is_available())
print("npu_count:", torch.npu.device_count())

assert torch.__version__.startswith("2.9.0")
assert torch_npu.__version__ == "2.9.0.post2"
assert triton.__version__ == "3.2.0"
assert triton_ascend_version == "3.2.1"
assert transformers.__version__.startswith("5.")
assert vllm.__version__ == "0.18.0"
assert vllm_ascend_version == "0.18.0"
assert torch.npu.is_available()
assert torch.npu.device_count() > 0
assert importlib.util.find_spec("transformers.models.qwen3_5")

if os.environ.get("DEEP_VERIFY") == "1":
    importlib.import_module("vllm.model_executor.models.qwen3_5")
    print("vllm_qwen3_5_import: ok")
PY

log "Done. Use the same PYTHON_BIN for training."
echo
echo "Note: pip may still report dependency conflicts for vllm/vllm-ascend metadata."
echo "For this CANN 9.0.0 setup, trust the version checks above instead:"
echo "  torch 2.9.0+cpu, torch-npu 2.9.0.post2, triton-ascend 3.2.1,"
echo "  vllm 0.18.0, vllm-ascend 0.18.0, transformers 5.x."
