# 沐曦 C500 环境安装

## 1. 获取镜像

运行 `mx-smi` 查看显卡。看到 C500 后，从[沐曦开发者平台](https://developer.metax-tech.com/softnova/docker?chip_name=%E6%9B%A6%E4%BA%91C500%E7%B3%BB%E5%88%97&package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=pytorch&frame_version=2.10&python_version=3.12)获取镜像仓库的登录凭据，然后拉取镜像。

```bash
mx-smi
IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64
sudo docker login cr.metax-tech.com
sudo docker pull "$IMAGE"
sudo docker image inspect "$IMAGE" --format '{{index .RepoDigests 0}}'
```

实验镜像摘要为 `sha256:1a10a6cc56741f5e84da5dd6f0aa9dc4cfd420d66188e43983c9a3efd9d85ab0`。已有相同摘要的镜像可跳过拉取。遇到 `pull access denied` 或 `token is expired` 时，使用开发者平台当前提供的凭据重新登录。

## 2. 启动容器

```bash
# 挂载 AFS 工作目录，指定可见的 C500 卡号。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
CARDS=0  # 四卡示例为 0,1,2,3，按实际分配的卡号填写
sudo docker run -it --name up-c500 \
  --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  --mount "type=bind,src=$AFS_MOUNT,dst=$AFS_MOUNT" \
  -e AFS_MOUNT="$AFS_MOUNT" -e CUDA_VISIBLE_DEVICES="$CARDS" \
  "$IMAGE" bash
```

## 3. 激活环境

```bash
# 在容器内准备系统依赖，复用镜像里的 PyTorch。
apt-get update && apt-get install -y git build-essential libgl1 libglib2.0-0t64 ca-certificates
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
UP_ROOT=${UP_ROOT:-$AFS_MOUNT/oujingfeng/up}
mkdir -p "$UP_ROOT/environments"
ENV="$UP_ROOT/environments/metax-c500"
/opt/conda/bin/python3 -m venv --system-site-packages "$ENV"
source "$ENV/bin/activate"

# 设置沐曦平台与 cuBridge 工具链，检查设备。
export PLATFORM=metax_cuda CUDA_HOME=/opt/maca/tools/cu-bridge
python -c 'import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))'
```

重新进入容器后，重新激活 AFS 上的环境。

```bash
# 激活 AFS 上的 Python 环境和 MACA 工具链。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
UP_ROOT=${UP_ROOT:-$AFS_MOUNT/oujingfeng/up}
ENV="$UP_ROOT/environments/metax-c500"
source "$ENV/bin/activate"
export PLATFORM=metax_cuda CUDA_HOME=/opt/maca/tools/cu-bridge
```

## 4. 定位实验文件和数据

```bash
# 设置 AFS 上的工作目录、实验文件和数据目录。
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export ASSETS="${ASSETS:-$UP_ROOT/assets/quickstart-20261209}"
export UP_IMAGENET_ROOT="${UP_IMAGENET_ROOT:-$UP_ROOT/datasets/imagenet-1k}"
export COCO_ROOT="${COCO_ROOT:-$UP_ROOT/datasets/coco2017}"
```

本次验收用的 ImageNet-1K 和 COCO 整理目录位于 `$UP_ROOT/code/quickstart-c500.4IH4mx/datasets/`，分别为 `imagenet` 和 `coco`。它们引用 `/mnt/data/up-local-oujingfeng-20261105-01/data` 中的原始数据。复用时需把原始数据目录按原路径挂入容器，并设置上面的两个数据变量。

在当前容器终端继续[安装 UP](../../README.md#安装-up)。
