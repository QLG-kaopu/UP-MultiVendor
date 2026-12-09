# 昇腾 910B 环境安装

## 1. 获取镜像

在算力平台选用以下 CANN 8.5.0 官方镜像，分配 910B 设备并挂载 AFS 工作目录。使用 Docker 时，先查看可分配的卡号并拉取镜像。

```bash
npu-smi info
IMAGE=swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11
DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
"${DOCKER[@]}" pull "$IMAGE"
```

实验镜像摘要为 `sha256:3faee0835b3900a2a77dbe02775fd34bc521d12e23eb8603f9c9f16013a9d015`（`linux/amd64` 为 `sha256:2dd3461307d039ccb83c8185ab888f27eefa149171fff02cf704b45088c43b22`）。

## 2. 启动容器

算力平台创建的容器可直接进入。自行用 Docker 启动时，按分配的物理卡号填写 `NPU_IDS`。

```bash
# 映射 NPU 和驱动目录，挂载 AFS 工作目录。
IMAGE=${IMAGE:-swr.cn-south-1.myhuaweicloud.com/ascendhub/cann:8.5.0-910b-ubuntu22.04-py3.11}
AFS_MOUNT=${AFS_MOUNT:-/data}
DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"
DATASET_SOURCE="${DATASET_SOURCE:-/opt/up-bench-local/data}"
mkdir -p "$UP_ROOT"
DATASETS=/datasets
NPU_IDS=(0)  # 四卡示例为 (0 1 2 3)，按实际分配的卡号填写
devices=(--device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc)
for id in "${NPU_IDS[@]}"; do
  devices+=(--device="/dev/davinci$id")
done

DOCKER=(docker)
if (( EUID != 0 )); then DOCKER=(sudo docker); fi
"${DOCKER[@]}" run --rm --pull=never -it --shm-size=16g \
  "${devices[@]}" \
  -v /usr/local/dcmi:/usr/local/dcmi \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi \
  -v /usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64:ro \
  -v /usr/local/Ascend/driver/version.info:/usr/local/Ascend/driver/version.info:ro \
  --mount "type=bind,src=$AFS_MOUNT,dst=$AFS_MOUNT" \
  --mount "type=bind,src=$UP_ROOT,dst=$UP_ROOT" \
  --mount "type=bind,src=$DATASET_SOURCE,dst=$DATASETS,readonly" \
  -e AFS_MOUNT="$AFS_MOUNT" -e DATA_ROOT="$DATA_ROOT" -e UP_ROOT="$UP_ROOT" \
  -e DATASETS="$DATASETS" \
  "$IMAGE" bash
```

## 3. 激活环境

```bash
# 在容器内新建 AFS 上的 Python 环境，安装配套的 PyTorch 和 torch-npu。
apt-get update && apt-get install -y git curl unzip util-linux build-essential libgl1 libglib2.0-0 ca-certificates
AFS_MOUNT=${AFS_MOUNT:-/data}
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"
mkdir -p "$DATA_ROOT/environments"
ENV="$DATA_ROOT/environments/ascend-910b"
python3.11 -m venv "$ENV"
source "$ENV/bin/activate"
python -m pip install --no-deps torch==2.7.1+cpu torchvision==0.22.1+cpu \
  --index-url https://download.pytorch.org/whl/cpu
python -m pip install filelock typing-extensions sympy networkx jinja2 fsspec pillow \
  'numpy==1.26.4' attrs cloudpickle decorator ml-dtypes psutil absl-py tornado \
  torch-npu==2.7.1.post2

# 加载 CANN，设置通信环境并检查设备。
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export PLATFORM=ascend_npu HCCL_EXEC_TIMEOUT=1800 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"  # 四卡示例为 0,1,2,3
npu-smi info
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count(), torch.npu.get_device_name(0))'
```

已有环境时直接在容器内激活。环境安装在其他位置时，先将 `ENV` 设为已有环境目录。按逻辑卡号设置 `ASCEND_RT_VISIBLE_DEVICES`。

```bash
# 重新进入容器后恢复 CANN 和虚拟环境。
AFS_MOUNT=${AFS_MOUNT:-/data}
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"
ENV=${ENV:-$DATA_ROOT/environments/ascend-910b}
export LD_LIBRARY_PATH="/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source "$ENV/bin/activate"
export PLATFORM=ascend_npu HCCL_EXEC_TIMEOUT=1800 OMP_NUM_THREADS=1 MPLBACKEND=Agg
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0}"
python -c 'import torch, torch_npu; print(torch.__version__, torch_npu.__version__, torch.npu.device_count(), torch.npu.get_device_name(0))'
```

## 4. 定位实验文件和数据

```bash
# 使用 910B 当前实例挂载的数据集和 AFS 上的实验文件。
export DATA_ROOT="${DATA_ROOT:-$AFS_MOUNT/oujingfeng/up}"
export UP_ROOT="${UP_ROOT:-$AFS_MOUNT/oujingfeng/up-work}"
export ASSETS="${ASSETS:-$DATA_ROOT/assets/quickstart-20261209}"
export CHECKPOINTS="${CHECKPOINTS:-$ASSETS/checkpoints}"
export TORCH_HOME="${TORCH_HOME:-$ASSETS/assets/torch}"
DATASETS="${DATASETS:-/datasets}"
export UP_IMAGENET_ROOT="${UP_IMAGENET_ROOT:-$DATASETS/imagenet}"
export COCO_ROOT="${COCO_ROOT:-$DATASETS/coco}"

# 沿用 910B 上 YOLO26s 的实测配置，关闭确定性算法。
YOLO26_PLATFORM_TRAIN_OPTS=(runtime.deterministic false dataset.recipe.deterministic false)
```

当前 910B 实例的数据源位于容器外的 `/opt/up-bench-local/data`，通过启动容器时的 `DATASET_SOURCE` 挂载到 `/datasets`。该位置在容器临时层中。换实例时将 `DATASET_SOURCE` 改为新实例上含 `imagenet` 和 `coco` 的目录。

在当前容器终端继续[安装 UP](../../README.md#安装-up)。
