# 沐曦 C500 安装与运行

在 C500 上安装一次 UP，即可通过任务 YAML 选择模型和数据集。下面以目标检测和图像分类为例，使用同一组命令训练、推理和评分。

## 1. 下载镜像和代码

运行 `mx-smi` 查看显卡。看到 C500 后，从[沐曦开发者平台](https://developer.metax-tech.com/softnova/docker?chip_name=%E6%9B%A6%E4%BA%91C500%E7%B3%BB%E5%88%97&package_kind=AI&dimension=docker&deliver_type=%E5%88%86%E5%B1%82%E5%8C%85&ai_frame=pytorch&frame_version=2.10&python_version=3.12)获取镜像仓库的登录凭据，然后拉取镜像。

```bash
mx-smi
IMAGE=cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64
sudo docker login cr.metax-tech.com
sudo docker pull "$IMAGE"
sudo docker image inspect "$IMAGE" --format '{{index .RepoDigests 0}}'
```

实验镜像摘要为 `sha256:1a10a6cc56741f5e84da5dd6f0aa9dc4cfd420d66188e43983c9a3efd9d85ab0`。已有相同摘要的镜像可跳过拉取。遇到 `pull access denied` 或 `token is expired` 时，使用开发者平台当前提供的凭据重新登录。

如果已经按 README 克隆了项目，进入 `up-work` 后直接执行第 2 节。

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
```

## 2. 启动容器

在 `up-work` 目录执行。`DATA_DIR` 下可存放多个数据集，`WEIGHTS_DIR` 用于存放已有的 UP 权重。已有目录可直接填绝对路径。

```bash
DATA_DIR="$PWD/data"
WEIGHTS_DIR="$PWD/weights"
CARDS=0,1,2,3  # 按实际分配的卡号填写
mkdir -p "$DATA_DIR" "$WEIGHTS_DIR"
sudo docker run -it --name up-c500 \
  --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  --mount "type=bind,src=$PWD,dst=/work" \
  --mount "type=bind,src=$DATA_DIR,dst=/datasets" \
  --mount "type=bind,src=$WEIGHTS_DIR,dst=/weights,readonly" \
  -w /work/UP-MultiVendor -e PLATFORM=metax_cuda \
  -e CUDA_HOME=/opt/maca/tools/cu-bridge -e CUDA_VISIBLE_DEVICES="$CARDS" \
  "$IMAGE" bash
```

## 3. 在容器内安装 UP

```bash
apt-get update && apt-get install -y git curl unzip build-essential \
  libgl1 libglib2.0-0t64 ca-certificates
/opt/conda/bin/python3 -m venv --system-site-packages .venv-metax_cuda
source .venv-metax_cuda/bin/activate
python -m pip install -r requirements/runtime.txt 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
python -m pip install --no-build-isolation --no-deps -e .
UP_BUILD_PLATFORM=metax_cuda MAX_JOBS=2 python setup.py build_ext --inplace
python -c 'import torch; from up.platform.metax_cuda import _C; print(torch.__version__, torch.cuda.device_count(), torch.cuda.get_device_name(0))'
```

退出容器后，用 `sudo docker start -ai up-c500` 重新进入，再运行 `cd /work/UP-MultiVendor && source .venv-metax_cuda/bin/activate` 激活环境。

## 4. 选择任务，准备数据

在容器内创建本次实验目录。

```bash
UP_ROOT=/work/UP-MultiVendor
mkdir -p /work/runs
RUN=$(mktemp -d /work/runs/run.XXXXXX)
cd "$RUN"
```

选择一份任务 YAML，按其 `dataset` 配置放置数据和标注。以下两组设置任选一组。

**目标检测示例**　下载 COCO 数据集，放到 `/datasets/coco`。YOLOX-S 的配置通过当前目录下的 `coco/` 读取数据。[COCO 下载页](https://cocodataset.org/#download)

```bash
CONFIG="$UP_ROOT/configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml"
ln -s /datasets/coco "$RUN/coco"
IMAGES=/datasets/coco/val2017
ANNOTATIONS=/datasets/coco/annotations/instances_val2017.json
EVALUATOR=coco
```

**图像分类示例**　将 ImageNet-1K 放到 `/datasets/imagenet`。ResNet50 的配置读取 `train/`、`val/` 和 `meta/` 下的训练、验证列表。[数据准备步骤](MAIN_EXPERIMENTS.md#imagenet-1k)

```bash
CONFIG="$UP_ROOT/configs/benchmarks/reference_aligned/resnet50_fair_native.yaml"
export UP_IMAGENET_ROOT=/datasets/imagenet UP_FAIR_OUTPUT_ROOT="$RUN/outputs"
IMAGES="$UP_IMAGENET_ROOT/val"
ANNOTATIONS="$UP_IMAGENET_ROOT/meta/val.txt"
EVALUATOR=imagenet
```

使用自己的数据集时，在任务 YAML 中配置读取方式、训练与验证路径、类别数及类别映射。将 `CONFIG` 指向这份 YAML，`IMAGES` 指向验证图片目录，`ANNOTATIONS` 指向与评测器匹配的标注。`python -m up eval --help` 可以查看已注册的评测器。DETR、YOLO26 等模型的源码和初始权重按各自配方准备。[模型准备步骤](MAIN_EXPERIMENTS.md#3-按所选模型准备输入) · [自定义评测器](../FRAMEWORK.md#离线评分)

## 5. 训练

`NG` 为训练卡数，以上两份实验配置均使用四卡。每卡 batch、轮数和学习率取自所选 YAML。

```bash
NG=4
python -m up train --config "$CONFIG" --ng "$NG" --launch pytorch \
  --opts runtime.platform "$PLATFORM" saver.save_dir "$RUN/outputs/checkpoints"
```

## 6. 推理

用训练得到的权重预测整个验证集。已有 UP 权重时，可跳过训练，将 `CHECKPOINT` 指向 `/weights/` 下与模型匹配的文件。

```bash
CHECKPOINT="$RUN/outputs/checkpoints/ckpt_best.pth"
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch \
  --ckpt "$CHECKPOINT" --img_path "$IMAGES" --batch-size 8 \
  --output "$RUN/val.jsonl" --opts runtime.platform "$PLATFORM"
```

预测单张图片时，将 `--img_path` 换成图片路径，`--output` 换成 `"$RUN/single.jsonl"`。要保存可视化结果，在 `--opts` 前加上 `--vis_dir "$RUN/vis"`。

## 7. 评分

将整个验证集的预测和标注传给所选评测器。上面的检测示例计算 COCO AP，分类示例计算 Top-1 和 Top-5。

```bash
python -m up eval "$EVALUATOR" --predictions "$RUN/val.jsonl" --annotations "$ANNOTATIONS"
```
