# 寒武纪 MLU590 环境安装

## 1. 获取镜像

在新服务器上安装 Docker 和与容器配套的寒武纪驱动。运行 `cnmon` 查看显卡，再从寒武纪或公司提供的渠道获取下面的 PyTorch 基础镜像。先把 `IMAGE_TAR` 设为实际收到的镜像文件路径。

```bash
cnmon
IMAGE=cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312
# 首次导入镜像时，先设置 IMAGE_TAR，再执行下一行
sudo docker load -i "${IMAGE_TAR:?请先设置镜像 tar 文件路径}"
sudo docker image inspect "$IMAGE" --format '{{.Id}}'
```

实验使用的基础镜像 ID 为 `sha256:13220534102365476f79aa447f4bf6d99900b0eb5ecdb93cda56b8e97a0c8e3a`，包含 Python 3.12、PyTorch 2.11.0 和 torch_mlu 1.33.1。已有相同镜像时可跳过 `docker load`。如果公司通过镜像仓库提供镜像，用给出的地址执行 `docker pull`，并将 `IMAGE` 设为拉取后的标签。

## 2. 启动容器

```bash
# 将分配的物理卡映射为容器内连续编号的设备。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
CARDS=(0)  # 四卡示例为 (0 1 2 3)，按实际分配的卡号填写
DEVICES=(--device /dev/cambricon_ctl)
for logical in "${!CARDS[@]}"; do
  physical=${CARDS[$logical]}
  DEVICES+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$logical")
  DEVICES+=(--device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$logical")
done

# 启动容器并挂载 AFS 工作目录。
sudo docker run -it --name up-mlu590 --shm-size=64g --ulimit nofile=65536:65536 \
  "${DEVICES[@]}" --mount "type=bind,src=$AFS_MOUNT,dst=$AFS_MOUNT" \
  -e AFS_MOUNT="$AFS_MOUNT" "$IMAGE" bash
```

## 3. 激活环境

```bash
# 定位 AFS，激活镜像内的 PyTorch 环境并检查 MLU 设备。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
ENV=/torch/venv3/pytorch
source "$ENV/bin/activate"
export PLATFORM=cambricon_mlu MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python -c 'import torch, torch_mlu; print(torch.__version__, torch_mlu.__version__, torch.mlu.device_count(), torch.mlu.get_device_name(0))'
```

## 4. 定位实验文件和数据

```bash
# 设置 AFS 上的工作目录、实验文件和数据目录。
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export ASSETS="${ASSETS:-$UP_ROOT/assets/quickstart-20261209}"
export UP_IMAGENET_ROOT="${UP_IMAGENET_ROOT:-$UP_ROOT/datasets/imagenet-1k}"
export COCO_ROOT="${COCO_ROOT:-$UP_ROOT/datasets/coco2017}"
```

本次验收的容器将已有数据挂到了 `/datasets`。复用时将两个数据变量分别指向 `/datasets/imagenet` 和 `/datasets/coco`。

在当前容器终端继续[安装 UP](../../README.md#安装-up)。
