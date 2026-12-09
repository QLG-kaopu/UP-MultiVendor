# NVIDIA 环境安装

## 激活已有 A800 环境

```bash
# 定位 AFS 上已有的 Python 和 CUDA 12.6。
AFS_MOUNT=${AFS_MOUNT:-/mnt/data}
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
ENV="${ENV:-$DATA_ROOT/environments/a800-cu126-up871618a}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"

# 激活 Python 环境并加载 CUDA 编译器和共享库。
source "$ENV/venv/bin/activate"
export VIRTUAL_ENV="$ENV/venv"
export PLATFORM=nvidia CUDA_HOME="$ENV/cuda-12.6" TORCH_CUDA_ARCH_LIST=8.0
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$ENV/gl:$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvidia-smi
```

## 安装新环境

以下命令适用于 Ubuntu 24.04 x86_64，需已安装 NVIDIA 驱动。新环境会建在 AFS 的 `environments/nvidia` 目录。

```bash
# 安装系统依赖和 CUDA 12.6 编译工具。
AFS_MOUNT=${AFS_MOUNT:-/mnt/data}
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}"
admin=()
if (( EUID != 0 )); then admin=(sudo); fi
"${admin[@]}" apt-get update
"${admin[@]}" apt-get install -y python3.12-venv python3.12-dev build-essential git curl libgl1 libglib2.0-0t64
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  curl -fsSLo /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  "${admin[@]}" dpkg -i /tmp/cuda-keyring.deb
  "${admin[@]}" apt-get update
  "${admin[@]}" apt-get install -y cuda-toolkit-12-6
fi

# 创建并激活 Python 环境，安装 CUDA 版 PyTorch。
mkdir -p "$DATA_ROOT/environments"
ENV="$DATA_ROOT/environments/nvidia"
python3.12 -m venv "$ENV"
source "$ENV/bin/activate"
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu126
export VIRTUAL_ENV="$ENV" PLATFORM=nvidia
export PATH="$VIRTUAL_ENV/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvidia-smi
```

## 选择可见卡和实验文件

```bash
# 单卡用 0，四卡用 0,1,2,3。按实际分配的卡号填写。
export CUDA_VISIBLE_DEVICES=0

# 使用 AFS 上已有的训练数据、实验权重和模型文件。
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export ASSETS="${ASSETS:-$DATA_ROOT/assets/main-recipes-20261208}"
export CHECKPOINTS="${CHECKPOINTS:-$DATA_ROOT/assets/quickstart-20261209/checkpoints}"
export UP_IMAGENET_ROOT="${UP_IMAGENET_ROOT:-$DATA_ROOT/datasets/imagenet-1k}"
export COCO_ROOT="${COCO_ROOT:-$DATA_ROOT/datasets/coco2017}"
export TORCH_HOME="${TORCH_HOME:-$ASSETS/assets/torch}"
```

在新建环境中使用 A800 时，安装 UP 前执行 `export TORCH_CUDA_ARCH_LIST=8.0`。

在当前终端继续[安装 UP](../../README.md#安装-up)。
