echo "================ SYSTEM ================"
date
hostname
whoami
pwd
uname -a
cat /etc/os-release | sed -n '1,8p'

echo
echo "================ NVIDIA / CUDA ================"
command -v nvidia-smi || true
nvidia-smi
nvidia-smi --query-gpu=index,name,driver_version,cuda_version,memory.total,memory.used,compute_cap --format=csv

echo
echo "================ CUDA TOOLKIT ================"
command -v nvcc || true
nvcc --version || true
ls -ld /usr/local/cuda* 2>/dev/null || true

echo
echo "================ PYTHON / TORCH ================"
which python3
python3 --version
python3 - <<'PY'
import importlib.util
print("torch found:", importlib.util.find_spec("torch") is not None)
if importlib.util.find_spec("torch"):
    import torch
    print("torch version:", torch.__version__)
    print("torch file:", torch.__file__)
    print("cuda available:", torch.cuda.is_available())
    print("cuda version built:", torch.version.cuda)
    print("device count:", torch.cuda.device_count())
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"gpu:{i} name={p.name} capability={p.major}.{p.minor} total_mem_GB={p.total_memory/1024**3:.1f}")
PY

echo
echo "================ KEY PACKAGES ================"
python3 -m pip show torch torchvision torchaudio vllm transformers ray tensordict flash-attn liger-kernel qwen-vl-utils qwen_vl_utils 2>/dev/null || true

echo
echo "================ PIP CHECK ================"
python3 -m pip check || true