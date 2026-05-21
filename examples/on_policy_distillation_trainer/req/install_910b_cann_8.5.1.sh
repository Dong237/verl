#!/usr/bin/env bash
# Install OPD + Qwen3.5 dependencies on Ascend 910B2C with CANN 8.5.1.
#
# This script is tuned for Merlin-style hosts where the Ascend driver/CANN,
# torch_npu, bytedray, and often a source-installed vLLM are preinstalled.
# It keeps compatible platform packages instead of blindly replacing them.
#
# Default target stack:
#   Python >=3.10,<3.12, normally 3.11
#   CANN 8.5.1
#   torch 2.9.0+cpu, torch-npu 2.9.0
#   triton 3.2.0, triton-ascend 3.2.0
#   vLLM 0.18.0, vLLM-Ascend 0.18.0rc1
#   transformers 5.3.0
#   ray/bytedray 2.10.0.73
#   tensordict 0.10.0, TransferQueue 0.1.6
#
# Evidence:
# - vLLM-Ascend version policy: v0.18.0rc1 maps to Python >=3.10,<3.12,
#   CANN 8.5.1, torch/torch-npu 2.9.0/2.9.0, triton-ascend 3.2.0.
#   https://docs.vllm.ai/projects/ascend/en/latest/community/versioning_policy.html
# - verl Ascend image docs list the 8.5.x stack with Python 3.11, torch 2.9.0,
#   torch_npu 2.9.0, vLLM 0.18.0, vLLM-Ascend 0.18.0, triton-ascend 3.2.0.
#   https://verl.readthedocs.io/en/latest/ascend_tutorial/get_start/dockerfile_build_guidance.html
# - Qwen3.5 is documented in Transformers and vLLM-Ascend.
#   https://huggingface.co/docs/transformers/main/en/model_doc/qwen3_5
#   https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/Qwen3.5-27B.html
# - Merlin's package index may not expose TransferQueue 0.1.7 even though
#   requirements-npu.txt pins it. verl's runtime fallback message points users
#   to TransferQueue 0.1.6, and the observed Merlin index exposes 0.1.6.
#
# Knobs:
#   PYTHON_BIN=/usr/local/bin/python3 bash ...
#   INSTALL_SCOPE=user|system              default: user
#   FORCE_REINSTALL_CORE=1                 reinstall torch/triton/vllm pins
#   INSTALL_RAY=0|1|auto                   default: auto, repair Ray if it is not Merlin Ray
#   INSTALL_BYTED_WANDB=0|1                default: 1
#   CHECK_QWEN35_VLLM_IMPORT=0|1           default: 1
#
# Do not use the CANN 9.0.0 installer on a CANN 8.5.1 host. The 9.0.0 stack
# intentionally pins torch-npu 2.9.0.post2 and triton-ascend 3.2.1.

set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd -- "$SCRIPT_DIR/../../.." && pwd)}"

INSTALL_SCOPE="${INSTALL_SCOPE:-user}"  # user or system
ALLOW_VIRTUALENV="${ALLOW_VIRTUALENV:-0}"
AUTO_INSTALL_PYTHON="${AUTO_INSTALL_PYTHON:-0}"
UV_PYTHON_VERSION="${UV_PYTHON_VERSION:-3.11.15}"
FORCE_REINSTALL_CORE="${FORCE_REINSTALL_CORE:-0}"
INSTALL_RAY="${INSTALL_RAY:-auto}"  # auto, 0, 1
INSTALL_BYTED_WANDB="${INSTALL_BYTED_WANDB:-1}"
CHECK_QWEN35_VLLM_IMPORT="${CHECK_QWEN35_VLLM_IMPORT:-1}"
DEEP_VERIFY="${DEEP_VERIFY:-0}"

CANN_VERSION_REQUIRED="${CANN_VERSION_REQUIRED:-8.5.1}"
TORCH_VERSION="${TORCH_VERSION:-2.9.0}"
TORCHVISION_VERSION="${TORCHVISION_VERSION:-0.24.0}"
TORCHAUDIO_VERSION="${TORCHAUDIO_VERSION:-2.9.0}"
TORCH_NPU_VERSION="${TORCH_NPU_VERSION:-2.9.0}"
TRITON_VERSION="${TRITON_VERSION:-3.2.0}"
TRITON_ASCEND_VERSION="${TRITON_ASCEND_VERSION:-3.2.0}"
VLLM_VERSION="${VLLM_VERSION:-0.18.0}"
VLLM_ASCEND_VERSION="${VLLM_ASCEND_VERSION:-0.18.0rc1}"
TRANSFORMERS_VERSION="${TRANSFORMERS_VERSION:-5.3.0}"
TENSORDICT_VERSION="${TENSORDICT_VERSION:-0.10.0}"
TRANSFERQUEUE_VERSION="${TRANSFERQUEUE_VERSION:-0.1.6}"
NUMPY_VERSION="${NUMPY_VERSION:-1.26.4}"
RAY_VERSION="${RAY_VERSION:-2.10.0.73}"
RAY_PACKAGES="${RAY_PACKAGES:-bytedray==${RAY_VERSION}}"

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

python_is_supported() {
  local py="$1"
  "$py" - <<'PY' >/dev/null 2>&1
import sys
raise SystemExit(0 if (3, 10) <= sys.version_info[:2] < (3, 12) else 1)
PY
}

install_python_with_uv() {
  local bootstrap_py
  local uv_bin
  local found_py

  [[ "$AUTO_INSTALL_PYTHON" == "1" ]] || return 1

  bootstrap_py="$(command -v python3 2>/dev/null || command -v python 2>/dev/null || true)"
  [[ -n "$bootstrap_py" ]] || return 1

  export PATH="$HOME/.local/bin:$PATH"

  if ! command -v uv >/dev/null 2>&1; then
    log "uv is missing; installing uv with ${bootstrap_py}"
    "$bootstrap_py" -m pip install --user --break-system-packages -U uv
    hash -r 2>/dev/null || true
  fi

  uv_bin="$(command -v uv 2>/dev/null || true)"
  [[ -n "$uv_bin" ]] || return 1

  log "Installing Python ${UV_PYTHON_VERSION} with uv"
  "$uv_bin" python install "$UV_PYTHON_VERSION"

  found_py="$("$uv_bin" python find "$UV_PYTHON_VERSION" 2>/dev/null || "$uv_bin" python find 3.11 2>/dev/null || true)"
  [[ -n "$found_py" ]] || return 1

  if python_is_supported "$found_py"; then
    PYTHON_BIN="$found_py"
    export PYTHON_BIN
    log "Using Python installed by uv: ${PYTHON_BIN}"
    return 0
  fi

  return 1
}

resolve_python() {
  local requested="${PYTHON_BIN:-}"
  local candidate
  local resolved
  local candidates=()

  if [[ -n "${requested}" ]]; then
    candidates+=("${requested}")
  fi

  candidates+=(
    "/usr/local/bin/python3"
    "/home/tiger/.local/bin/python3.11"
    "${HOME}/.local/bin/python3.11"
    "/home/tiger/.local/share/uv/python/cpython-3.11.15-linux-x86_64-gnu/bin/python3.11"
    "/home/tiger/.local/share/uv/python/cpython-3.11-linux-x86_64-gnu/bin/python3.11"
    "python3.11"
    "python3"
    "python"
  )

  for candidate in "${candidates[@]}"; do
    if [[ "${candidate}" == */* ]]; then
      [[ -x "${candidate}" ]] || continue
      resolved="${candidate}"
    else
      resolved="$(command -v "${candidate}" 2>/dev/null || true)"
      [[ -n "${resolved}" ]] || continue
    fi

    if python_is_supported "${resolved}"; then
      PYTHON_BIN="${resolved}"
      export PYTHON_BIN
      return
    fi
  done

  install_python_with_uv && return

  echo "ERROR: Could not find Python >=3.10,<3.12." >&2
  if [[ -n "${requested}" ]]; then
    echo "Requested PYTHON_BIN=${requested}, but it is missing or unsupported." >&2
  fi
  echo "Expose Python 3.11 manually, then rerun with:" >&2
  echo "  PYTHON_BIN=/usr/local/bin/python3 bash $0" >&2
  exit 1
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
    /usr/local/Ascend/cann-8.5.1/set_env.sh \
    /usr/local/Ascend/cann-8.5.0/set_env.sh \
    /usr/local/Ascend/cann/set_env.sh \
    /usr/local/Ascend/nnal/atb/set_env.sh; do
    if [[ -f "$env_file" ]]; then
      log "Sourcing $env_file"
      source "$env_file"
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
    /usr/local/Ascend/cann-8.5.0/x86_64-linux/ascend_toolkit_install.info
    /usr/local/Ascend/cann/x86_64-linux/ascend_toolkit_install.info
  )

  local info_file
  for info_file in "${candidates[@]}"; do
    if [[ -f "$info_file" ]]; then
      printf '%s\n' "$info_file"
      return 0
    fi
  done
  return 1
}

check_torch_stack() {
  "$PYTHON_BIN" - <<PY
import importlib.metadata as metadata
import sys

import torch
import torch_npu
import torchvision
import torchaudio
import triton

expected = {
    "torch": "${TORCH_VERSION}",
    "torchvision": "${TORCHVISION_VERSION}",
    "torchaudio": "${TORCHAUDIO_VERSION}",
    "torch_npu": "${TORCH_NPU_VERSION}",
    "triton": "${TRITON_VERSION}",
    "triton-ascend": "${TRITON_ASCEND_VERSION}",
}
actual = {
    "torch": torch.__version__,
    "torchvision": torchvision.__version__,
    "torchaudio": torchaudio.__version__,
    "torch_npu": torch_npu.__version__,
    "triton": triton.__version__,
    "triton-ascend": metadata.version("triton-ascend"),
}
ok = (
    actual["torch"].startswith(expected["torch"])
    and actual["torchvision"].startswith(expected["torchvision"])
    and actual["torchaudio"].startswith(expected["torchaudio"])
    and actual["torch_npu"] == expected["torch_npu"]
    and actual["triton"] == expected["triton"]
    and actual["triton-ascend"] == expected["triton-ascend"]
)
if not ok:
    print("Torch stack mismatch:", actual, "expected:", expected, file=sys.stderr)
    raise SystemExit(1)
PY
}

check_python_stack_piece() {
  local kind="$1"
  local expected="$2"
  "$PYTHON_BIN" - "$kind" "$expected" <<'PY'
import importlib
import importlib.metadata as metadata
import sys

kind, expected = sys.argv[1:3]

if kind == "vllm":
    module = importlib.import_module("vllm")
    actual = module.__version__
    if not actual.startswith(expected):
        raise SystemExit(f"vllm mismatch: {actual} != {expected}")
elif kind == "vllm-ascend":
    actual = metadata.version("vllm-ascend")
    if actual != expected:
        raise SystemExit(f"vllm-ascend mismatch: {actual} != {expected}")
elif kind == "transformers":
    module = importlib.import_module("transformers")
    actual = module.__version__
    if actual != expected:
        raise SystemExit(f"transformers mismatch: {actual} != {expected}")
elif kind == "ray":
    module = importlib.import_module("ray")
    ray_version = module.__version__
    try:
        bytedray_version = metadata.version("bytedray")
    except metadata.PackageNotFoundError:
        bytedray_version = None
    if ray_version != expected or bytedray_version != expected:
        raise SystemExit(f"ray mismatch: ray={ray_version}, bytedray={bytedray_version}, expected={expected}")
elif kind == "tensordict":
    actual = metadata.version("tensordict")
    if actual != expected:
        raise SystemExit(f"tensordict mismatch: {actual} != {expected}")
elif kind == "TransferQueue":
    actual = metadata.version("TransferQueue")
    if actual != expected:
        raise SystemExit(f"TransferQueue mismatch: {actual} != {expected}")
else:
    raise SystemExit(f"unknown check kind: {kind}")
PY
}

install_torch_stack() {
  log "Install torch ${TORCH_VERSION}+cpu and torch-npu ${TORCH_NPU_VERSION}"
  pip_install \
    "numpy==${NUMPY_VERSION}" \
    "typing-extensions>=4.10.0" \
    filelock fsspec jinja2 networkx "sympy>=1.13.3" pillow \
    attrs==24.2.0 decorator==5.1.1 psutil==6.0.0 scipy==1.13.1 pyyaml
  pip_install --force-reinstall --no-deps --index-url "$TORCH_CPU_INDEX_URL" \
    "torch==${TORCH_VERSION}+cpu" \
    "torchvision==${TORCHVISION_VERSION}+cpu" \
    "torchaudio==${TORCHAUDIO_VERSION}+cpu"
  pip_install --force-reinstall --no-deps \
    --extra-index-url "$ASCEND_PYPI_URL" \
    --extra-index-url "$ASCEND_VARIANT_URL" \
    "torch-npu==${TORCH_NPU_VERSION}"
  pip_install --force-reinstall \
    --extra-index-url "$ASCEND_PYPI_URL" \
    --extra-index-url "$ASCEND_VARIANT_URL" \
    "triton-ascend==${TRITON_ASCEND_VERSION}"
}

restore_final_pins() {
  log "Restore final CANN 8.5.1 pins after dependency resolution"
  pip_install --force-reinstall --no-deps --index-url "$TORCH_CPU_INDEX_URL" \
    "torch==${TORCH_VERSION}+cpu" \
    "torchvision==${TORCHVISION_VERSION}+cpu" \
    "torchaudio==${TORCHAUDIO_VERSION}+cpu"
  pip_install --force-reinstall --no-deps \
    --extra-index-url "$ASCEND_PYPI_URL" \
    --extra-index-url "$ASCEND_VARIANT_URL" \
    "torch-npu==${TORCH_NPU_VERSION}"
  pip_install --force-reinstall \
    --extra-index-url "$ASCEND_PYPI_URL" \
    --extra-index-url "$ASCEND_VARIANT_URL" \
    "triton-ascend==${TRITON_ASCEND_VERSION}"
  pip_install --force-reinstall --no-deps \
    "numpy==${NUMPY_VERSION}" \
    "transformers==${TRANSFORMERS_VERSION}" \
    "tensordict==${TENSORDICT_VERSION}" \
    "TransferQueue==${TRANSFERQUEUE_VERSION}"
}

resolve_python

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

if [[ -n "${VIRTUAL_ENV:-}" && "${ALLOW_VIRTUALENV}" != "1" ]]; then
  die "A virtualenv is active. Set ALLOW_VIRTUALENV=1 only if you know torch_npu/CANN paths are visible inside it."
fi

need "$PYTHON_BIN"
need g++
[[ -d "$REPO_ROOT/verl" ]] || die "REPO_ROOT is not a verl checkout: $REPO_ROOT"

log "Python preflight"
"$PYTHON_BIN" - <<'PY'
import sys

print("python:", sys.executable)
print("version:", sys.version)
if not ((3, 10) <= sys.version_info[:2] < (3, 12)):
    raise SystemExit("Use Python >=3.10,<3.12, normally Python 3.11.")
PY
"$PYTHON_BIN" -m pip --version

source_ascend_env

CANN_INFO="$(find_cann_info || true)"
[[ -n "$CANN_INFO" ]] || die "Cannot find Ascend CANN install info."
log "CANN version"
grep -E '^(package_name|version|path)=' "$CANN_INFO" || true
grep -Fqx "version=${CANN_VERSION_REQUIRED}" "$CANN_INFO" \
  || die "This script targets CANN ${CANN_VERSION_REQUIRED}. Found: $(grep -E '^version=' "$CANN_INFO" || true)"

if command -v npu-smi >/dev/null 2>&1; then
  log "NPU inventory"
  npu-smi info
fi

log "Upgrade pip/build tools"
pip_install --upgrade pip setuptools wheel packaging cmake ninja pybind11 cython setuptools-scm

if [[ "$FORCE_REINSTALL_CORE" == "1" ]]; then
  log "FORCE_REINSTALL_CORE=1, removing core packages first"
  pip_uninstall torch-npu torch_npu torch torchvision torchaudio triton triton-ascend vllm vllm-ascend transformers TransferQueue tensordict
fi

if [[ "$FORCE_REINSTALL_CORE" == "1" ]] || ! check_torch_stack >/dev/null 2>&1; then
  install_torch_stack
else
  log "Keep existing compatible torch/torch_npu/triton stack"
  check_torch_stack
fi

if [[ "$FORCE_REINSTALL_CORE" == "1" ]] || ! check_python_stack_piece transformers "$TRANSFORMERS_VERSION" >/dev/null 2>&1; then
  log "Install Transformers ${TRANSFORMERS_VERSION}"
  pip_install --force-reinstall --no-deps "transformers==${TRANSFORMERS_VERSION}"
else
  log "Keep existing compatible Transformers ${TRANSFORMERS_VERSION}"
fi

if [[ "$FORCE_REINSTALL_CORE" == "1" ]] || ! check_python_stack_piece vllm "$VLLM_VERSION" >/dev/null 2>&1; then
  log "Install vLLM ${VLLM_VERSION}"
  pip_install "vllm==${VLLM_VERSION}"
else
  log "Keep existing compatible vLLM ${VLLM_VERSION}"
fi

if [[ "$FORCE_REINSTALL_CORE" == "1" ]] || ! check_python_stack_piece vllm-ascend "$VLLM_ASCEND_VERSION" >/dev/null 2>&1; then
  log "Install vLLM-Ascend ${VLLM_ASCEND_VERSION}"
  pip_install --force-reinstall --no-deps --no-build-isolation \
    --extra-index-url "$ASCEND_PYPI_URL" \
    --extra-index-url "$ASCEND_VARIANT_URL" \
    "vllm-ascend==${VLLM_ASCEND_VERSION}"
else
  log "Keep existing compatible vLLM-Ascend ${VLLM_ASCEND_VERSION}"
fi

log "Install verl/OPD runtime packages"
pip_install \
  "numpy==${NUMPY_VERSION}" \
  accelerate codetiming datasets dill hydra-core pandas "peft>=0.15.2" "pyarrow>=19.0.0" \
  pylatexenc "tensordict==${TENSORDICT_VERSION}" "torchdata==0.11.0" packaging tensorboard \
  qwen-vl-utils mathruler math-verify latex2sympy2_extended hf-transfer \
  "TransferQueue==${TRANSFERQUEUE_VERSION}" \
  "fastapi<0.124.0" "opencv-python-headless<=4.11.0.86" pandas-stubs quart \
  sentencepiece safetensors

case "$INSTALL_RAY" in
  1)
    log "Install Merlin Ray package: ${RAY_PACKAGES}"
    pip_uninstall ray bytedray
    # shellcheck disable=SC2086
    pip_install --force-reinstall ${RAY_PACKAGES}
    ;;
  auto)
    if check_python_stack_piece ray "$RAY_VERSION" >/dev/null 2>&1; then
      log "Keep existing compatible Ray/bytedray ${RAY_VERSION}"
    else
      log "Ray is missing or not Merlin Ray ${RAY_VERSION}; installing ${RAY_PACKAGES}"
      pip_uninstall ray bytedray
      # shellcheck disable=SC2086
      pip_install --force-reinstall ${RAY_PACKAGES}
    fi
    ;;
  0)
    log "Skipping Ray install by request"
    ;;
  *)
    die "INSTALL_RAY must be auto, 0, or 1, got: $INSTALL_RAY"
    ;;
esac

if [[ "$INSTALL_BYTED_WANDB" == "1" ]]; then
  log "Install ByteDance W&B adapter"
  pip_uninstall wandb byted-wandb
  pip_install --no-cache-dir --force-reinstall -U byted-wandb
else
  log "Skipping byted-wandb install by request"
fi

restore_final_pins

log "Install verl editable without letting pip change the pinned stack"
pip_install --no-deps -v -e "$REPO_ROOT"

log "Verify"
"$PYTHON_BIN" - <<PY
import importlib
import importlib.metadata as metadata
import importlib.util
import os
import sys

import ray
import torch
import torch_npu
import transformers
import triton
import vllm
import vllm_ascend
import verl

try:
    bytedray_version = metadata.version("bytedray")
except metadata.PackageNotFoundError:
    bytedray_version = None

versions = {
    "torch": torch.__version__,
    "torch-npu": torch_npu.__version__,
    "torchvision": metadata.version("torchvision"),
    "torchaudio": metadata.version("torchaudio"),
    "triton": triton.__version__,
    "triton-ascend": metadata.version("triton-ascend"),
    "transformers": transformers.__version__,
    "vllm": vllm.__version__,
    "vllm-ascend": metadata.version("vllm-ascend"),
    "ray": ray.__version__,
    "bytedray": bytedray_version,
    "tensordict": metadata.version("tensordict"),
    "TransferQueue": metadata.version("TransferQueue"),
    "verl": getattr(verl, "__version__", "import ok"),
}

wandb_dists = {}
for dist in metadata.distributions():
    name = dist.metadata.get("Name", "")
    normalized = name.lower().replace("_", "-")
    if normalized in {"wandb", "byted-wandb"}:
        wandb_dists[normalized] = dist.version

for name, version in versions.items():
    print(f"{name}: {version}")
print("wandb distributions:", wandb_dists)
print("python:", sys.executable)
print("npu_available:", torch.npu.is_available())
print("npu_count:", torch.npu.device_count())

assert versions["torch"].startswith("${TORCH_VERSION}"), versions
assert versions["torchvision"].startswith("${TORCHVISION_VERSION}"), versions
assert versions["torchaudio"].startswith("${TORCHAUDIO_VERSION}"), versions
assert versions["torch-npu"] == "${TORCH_NPU_VERSION}", versions
assert versions["triton"] == "${TRITON_VERSION}", versions
assert versions["triton-ascend"] == "${TRITON_ASCEND_VERSION}", versions
assert versions["transformers"] == "${TRANSFORMERS_VERSION}", versions
assert versions["vllm"].startswith("${VLLM_VERSION}"), versions
assert versions["vllm-ascend"] == "${VLLM_ASCEND_VERSION}", versions
assert versions["ray"] == "${RAY_VERSION}", versions
assert versions["bytedray"] == "${RAY_VERSION}", versions
assert versions["tensordict"] == "${TENSORDICT_VERSION}", versions
assert versions["TransferQueue"] == "${TRANSFERQUEUE_VERSION}", versions
assert torch.npu.is_available(), "torch.npu is not available"
assert torch.npu.device_count() > 0, "No visible NPU devices"

if "${INSTALL_BYTED_WANDB}" == "1":
    assert "byted-wandb" in wandb_dists, wandb_dists
    assert "wandb" not in wandb_dists, wandb_dists

torch.npu.set_device(0)
zero = torch.zeros(1, device="npu")
torch.npu.synchronize()
print("npu_zero_smoke:", zero.cpu().tolist())

assert importlib.util.find_spec("transformers.models.qwen3_5"), "Transformers Qwen3.5 module not found"

if "${CHECK_QWEN35_VLLM_IMPORT}" == "1":
    importlib.import_module("vllm.model_executor.models.qwen3_5")
    print("vllm_qwen3_5_import: ok")

wandb_backend = None
for module_name in ("wandb", "byted_wandb"):
    try:
        module = importlib.import_module(module_name)
    except Exception:
        continue
    if hasattr(module, "init"):
        wandb_backend = module_name
        break
if "${INSTALL_BYTED_WANDB}" == "1":
    assert wandb_backend is not None
print("wandb_backend:", wandb_backend)

if os.environ.get("DEEP_VERIFY") == "1":
    print("deep_verify: enabled")
PY

log "Done. Use the same PYTHON_BIN for training."
echo
echo "Final CANN 8.5.1 OPD/Qwen3.5 pins:"
echo "  torch ${TORCH_VERSION}+cpu, torch-npu ${TORCH_NPU_VERSION}, triton-ascend ${TRITON_ASCEND_VERSION}"
echo "  vllm ${VLLM_VERSION}, vllm-ascend ${VLLM_ASCEND_VERSION}, transformers ${TRANSFORMERS_VERSION}"
echo "  tensordict ${TENSORDICT_VERSION}, TransferQueue ${TRANSFERQUEUE_VERSION}"
