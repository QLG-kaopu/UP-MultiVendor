# 沐曦 C500 环境安装

## 1. 获取镜像

运行 `mx-smi` 查看显卡。看到 C500 后，从[沐曦开发者平台](https://developer.metax-tech.com/softnova/docker?chip_name=%E6%9B%A6%E4%BA%91C500%E7%B3%BB%E5%88%97&package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=pytorch&frame_version=2.10&python_version=3.12)获取镜像仓库的登录凭据，然后拉取镜像。

```bash
mx-smi
IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64
DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
"${DOCKER[@]}" login cr.metax-tech.com
"${DOCKER[@]}" pull "$IMAGE"
"${DOCKER[@]}" image inspect "$IMAGE" --format '{{index .RepoDigests 0}}'
```

实验镜像摘要为 `sha256:1a10a6cc56741f5e84da5dd6f0aa9dc4cfd420d66188e43983c9a3efd9d85ab0`。已有相同摘要的镜像可跳过拉取。遇到 `pull access denied` 或 `token is expired` 时，使用开发者平台当前提供的凭据重新登录。

## 2. 启动容器

```bash
# 在服务器上拉取源码，工作目录可自行设置。
IMAGE=${IMAGE:-cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64}
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"
mkdir -p "$UP_ROOT/code"
WORK=$(mktemp -d "$UP_ROOT/code/c500-install.XXXXXX")
REPO_URL=${REPO_URL:-https://ghfast.top/https://github.com/jingfengou/UP-MultiVendor.git}
REPO="$WORK/repo"
git clone --depth 1 -b main "$REPO_URL" "$REPO" &&

# 挂载 AFS、源码目录及 C500 当前使用的原始数据。
CARDS=0  # 四卡示例为 0,1,2,3，按实际分配的卡号填写
DATASET_SOURCE=${DATASET_SOURCE-/mnt/data/up-local-oujingfeng-20261105-01/data}
DATA_MOUNT=()
if [[ -n ${DATASET_SOURCE:-} ]]; then
  DATA_MOUNT=(--mount "type=bind,src=$DATASET_SOURCE,dst=$DATASET_SOURCE,readonly")
fi
DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
"${DOCKER[@]}" run --rm --pull=never -it \
  --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  --mount "type=bind,src=$AFS_MOUNT,dst=$AFS_MOUNT" \
  --mount "type=bind,src=$UP_ROOT,dst=$UP_ROOT" \
  "${DATA_MOUNT[@]}" \
  -e AFS_MOUNT="$AFS_MOUNT" -e DATA_ROOT="$DATA_ROOT" -e UP_ROOT="$UP_ROOT" \
  -e WORK="$WORK" -e REPO="$REPO" \
  -e CUDA_VISIBLE_DEVICES="$CARDS" \
  "$IMAGE" bash
```

## 3. 激活环境

新启动的容器先安装系统库。已有可用容器可直接激活环境。

```bash
apt-get update && apt-get install -y build-essential libgl1 libglib2.0-0t64 ca-certificates
```

需要新建环境时执行以下命令。

```bash
# 在 AFS 上创建环境，复用镜像里的 PyTorch。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
DATA_ROOT=${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}
ENV="${ENV:-$DATA_ROOT/environments/metax-c500}"
mkdir -p "$(dirname "$ENV")"
/opt/conda/bin/python3 -m venv --system-site-packages "$ENV"
```

当前实验服务器已有环境位于 `$AFS_MOUNT/oujingfeng/up/code/quickstart-c500.4IH4mx/env`。

```bash
# 激活 AFS 上的 Python 环境和 MACA 工具链。
AFS_MOUNT=${AFS_MOUNT:-/mnt/afs}
DATA_ROOT=${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}
ENV=${ENV:-$DATA_ROOT/code/quickstart-c500.4IH4mx/env}
source "$ENV/bin/activate"
export PLATFORM=metax_cuda CUDA_HOME=/opt/maca/tools/cu-bridge
python -c 'import torch; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))'
```

## 4. 定位实验文件和数据

```bash
# 使用 C500 已整理的数据目录和 AFS 上的实验权重。
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"
export ASSETS="${ASSETS:-$DATA_ROOT/assets/quickstart-20261209}"
export CHECKPOINTS="${CHECKPOINTS:-$ASSETS/checkpoints}"
export TORCH_HOME="${TORCH_HOME:-$ASSETS/assets/torch}"
DATASETS="${DATASETS:-$DATA_ROOT/code/quickstart-c500.4IH4mx/datasets}"
export UP_IMAGENET_ROOT="${UP_IMAGENET_ROOT:-$DATASETS/imagenet}"
export COCO_ROOT="${COCO_ROOT:-$DATASETS/coco}"
```

实验数据整理目录位于 `$DATA_ROOT/code/quickstart-c500.4IH4mx/datasets`，其中图片引用 `/mnt/data/up-local-oujingfeng-20261105-01/data`。启动容器时需把这份数据按原路径挂载。使用其他数据时，启动容器前设置 `DATASET_SOURCE`，容器内将 `DATASETS` 指向新的整理目录。

在当前容器终端继续[安装 UP](../../README.md#安装-up)。
