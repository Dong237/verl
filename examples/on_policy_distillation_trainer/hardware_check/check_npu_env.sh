#!/usr/bin/env bash
set -u

echo "==================== SYSTEM ===================="
date
hostname
whoami
pwd
uname -a
arch
cat /etc/os-release 2>/dev/null || true

echo
echo "==================== ASCEND BASIC ===================="
command -v npu-smi || true
command -v hccn_tool || true
command -v msnpureport || true
command -v ascend-dmi || true

echo
echo "==================== NPU-SMI ===================="
npu-smi info || true

echo
echo "==================== DRIVER / FIRMWARE FILES ===================="
for f in \
  /usr/local/Ascend/driver/version.info \
  /usr/local/Ascend/firmware/version.info \
  /usr/local/Ascend/driver/driver_version.info \
  /usr/local/Ascend/ascend-toolkit/latest/version.info \
  /usr/local/Ascend/ascend-toolkit/latest/*/ascend_toolkit_install.info \
  /usr/local/Ascend/nnal/atb/latest/atb_install.info \
  /usr/local/Ascend/nnal/atb/set_env.sh
do
  echo "---- $f ----"
  cat $f 2>/dev/null || true
done

echo
echo "==================== ASCEND INSTALL TREE ===================="
ls -lah /usr/local/Ascend 2>/dev/null || true
find /usr/local/Ascend -maxdepth 4 -type f \( \
  -name "*install.info" -o \
  -name "version.info" -o \
  -name "*version*.info" \
\) 2>/dev/null | sort

echo
echo "==================== ASCEND ENV VARS ===================="
env | sort | grep -E 'ASCEND|CANN|HCCL|NPU|ATB|ACL|TBE|MS_|RAY_EXPERIMENTAL_NOSET_ASCEND' || true

echo
echo "==================== LIBRARY PATHS CONTAINING ASCEND ===================="
echo "$PATH" | tr ':' '\n' | grep -i Ascend || true
echo "$LD_LIBRARY_PATH" | tr ':' '\n' | grep -i Ascend || true
echo "$PYTHONPATH" | tr ':' '\n' | grep -i Ascend || true

echo
echo "==================== HCCN / NPU NETWORK ===================="
if command -v hccn_tool >/dev/null 2>&1; then
  for i in $(seq 0 15); do
    echo "---- hccn_tool device $i vnic ----"
    hccn_tool -i "$i" -vnic -g 2>/dev/null || true
  done
else
  echo "hccn_tool not found"
fi

echo
echo "==================== SUPERPOD / SDID INFO ===================="
for i in $(seq 0 15); do
  echo "---- npu $i spod-info ----"
  npu-smi info -t spod-info -i "$i" -c 0 2>/dev/null || true
  npu-smi info -t spod-info -i "$i" -c 1 2>/dev/null || true
done

echo
echo "==================== PYTHON / TORCH / TORCH_NPU ===================="
which python3 || true
python3 -V || true
python3 - <<'PY'
import os, sys, platform, importlib.util

print("python executable:", sys.executable)
print("python version:", sys.version.replace("\n", " "))
print("platform:", platform.platform())
print("ASCEND_RT_VISIBLE_DEVICES:", os.environ.get("ASCEND_RT_VISIBLE_DEVICES"))

def show_pkg(name):
    spec = importlib.util.find_spec(name)
    print(f"{name} found:", bool(spec))
    if spec:
        try:
            mod = __import__(name)
            print(f"{name} version:", getattr(mod, "__version__", "unknown"))
            print(f"{name} file:", getattr(mod, "__file__", "unknown"))
        except Exception as e:
            print(f"{name} import error:", repr(e))

for name in ["torch", "torch_npu", "transformers", "vllm", "ray", "verl"]:
    show_pkg(name)

try:
    import torch
    print("torch version:", torch.__version__)
    print("torch cuda available:", torch.cuda.is_available())
except Exception as e:
    print("torch check error:", repr(e))

try:
    import torch
    import torch_npu
    print("torch_npu imported OK")
    print("torch.npu.is_available:", torch.npu.is_available())
    print("torch.npu.device_count:", torch.npu.device_count())
    for i in range(torch.npu.device_count()):
        try:
            print(f"npu:{i} name:", torch.npu.get_device_name(i))
        except Exception as e:
            print(f"npu:{i} name error:", repr(e))
except Exception as e:
    print("torch_npu runtime check error:", repr(e))
PY

echo
echo "==================== PIP PACKAGES ===================="
python3 -m pip list 2>/dev/null | grep -Ei 'torch|npu|ascend|cann|vllm|ray|transformers|verl|hccl|te|acl' || true

echo
echo "==================== RAY ===================="
ray status 2>/dev/null || true

echo
echo "==================== DONE ===================="