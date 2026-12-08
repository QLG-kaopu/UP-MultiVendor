# NVIDIA 环境安装

以下以 Ubuntu 24.04 x86_64、CUDA Toolkit 12.6 和 Python 3.12 为例。在仓库根目录执行。

## 安装编译工具

```bash
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
admin=(); if (( EUID != 0 )); then admin=(sudo); fi
"${admin[@]}" apt-get update
"${admin[@]}" apt-get install -y python3.12-venv python3.12-dev build-essential curl unzip util-linux libgl1 libglib2.0-0t64
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  curl -fsSLo /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  "${admin[@]}" dpkg -i /tmp/cuda-keyring.deb
  "${admin[@]}" apt-get update && "${admin[@]}" apt-get install -y cuda-toolkit-12-6
fi
```

## 安装 PyTorch

```bash
python3.12 -m venv .venv-nvidia
source .venv-nvidia/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
```

在当前终端继续[安装 UP](../../README.md#安装-up)。
