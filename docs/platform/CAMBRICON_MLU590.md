# 寒武纪 MLU590 环境安装

## 1. 获取镜像

在新服务器上安装 Docker 和与容器配套的寒武纪驱动。运行 `cnmon` 查看显卡。需要导入镜像时，从寒武纪或公司提供的渠道获取镜像，并将 `IMAGE_TAR` 设为镜像文件路径。

```bash
cnmon
IMAGE=${IMAGE:-cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312}
DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
if ! "${DOCKER[@]}" image inspect "$IMAGE" >/dev/null 2>&1; then
  "${DOCKER[@]}" load -i "${IMAGE_TAR:?请先设置镜像 tar 文件路径}"
fi
"${DOCKER[@]}" image inspect "$IMAGE" --format '{{.Id}}'
```

实验使用的基础镜像 ID 为 `sha256:13220534102365476f79aa447f4bf6d99900b0eb5ecdb93cda56b8e97a0c8e3a`，包含 Python 3.12、PyTorch 2.11.0 和 torch_mlu 1.33.1。已有相同镜像时可跳过 `docker load`。如果公司通过镜像仓库提供镜像，用给出的地址执行 `docker pull`，并将 `IMAGE` 设为拉取后的标签。

## 2. 启动容器

```bash
# 使用已导入的寒武纪镜像。
IMAGE=${IMAGE:-cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312}

# 将分配的物理卡映射为容器内连续编号的设备。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"
mkdir -p "$UP_ROOT"
CARDS=(0)  # 四卡示例为 (0 1 2 3)，按实际分配的卡号填写
DEVICES=(--device /dev/cambricon_ctl)
for logical in "${!CARDS[@]}"; do
  physical=${CARDS[$logical]}
  DEVICES+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$logical")
  DEVICES+=(--device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$logical")
done

# 将服务器上已有的 ImageNet 和 COCO 挂载到容器的 /datasets。
DATASET_SOURCE=${DATASET_SOURCE:-/data1/up-work/data}

# 启动容器并挂载 AFS 工作目录。
DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
"${DOCKER[@]}" run --rm --pull=never -it --shm-size=64g --ulimit nofile=65536:65536 \
  "${DEVICES[@]}" --mount "type=bind,src=$AFS_MOUNT,dst=$AFS_MOUNT" \
  --mount "type=bind,src=$UP_ROOT,dst=$UP_ROOT" \
  --mount "type=bind,src=$DATASET_SOURCE,dst=/datasets,readonly" \
  -e AFS_MOUNT="$AFS_MOUNT" -e DATA_ROOT="$DATA_ROOT" -e UP_ROOT="$UP_ROOT" \
  "$IMAGE" bash
```

## 3. 激活环境

在上一步启动的容器内执行。

```bash
# 定位 AFS，激活镜像内的 PyTorch 环境并检查 MLU 设备。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
ENV="${ENV:-/torch/venv3/pytorch}"
source "$ENV/bin/activate"
export PLATFORM=cambricon_mlu MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python -c 'import torch, torch_mlu; print(torch.__version__, torch_mlu.__version__, torch.mlu.device_count(), torch.mlu.get_device_name(0))'
```

## 4. 定位实验文件和数据

```bash
# 使用 AFS 上的依赖与实验权重，并读取挂载到容器的训练数据。
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"
export ASSETS="${ASSETS:-$DATA_ROOT/assets/quickstart-20261209}"
export CHECKPOINTS="${CHECKPOINTS:-$ASSETS/checkpoints}"
export TORCH_HOME="${TORCH_HOME:-$ASSETS/assets/torch}"
export UP_IMAGENET_ROOT="${UP_IMAGENET_ROOT:-/datasets/imagenet}"
export COCO_ROOT="${COCO_ROOT:-/datasets/coco}"
```

当前数据源位于服务器数据盘 `/data1/up-work/data`，启动容器时挂载到 `/datasets`。换机器时，在启动容器前将 `DATASET_SOURCE` 设为含 `imagenet` 和 `coco` 的数据目录。

在当前容器终端继续[安装 UP](../../README.md#安装-up)。
