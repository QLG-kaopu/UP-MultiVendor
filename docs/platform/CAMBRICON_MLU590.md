# 寒武纪 MLU590 安装与运行

在 MLU590 上安装一次 UP，即可通过任务 YAML 选择模型和数据集。下面以目标检测和图像分类为例，使用同一组命令训练、推理和评分。

## 1. 下载镜像和代码

在新服务器上安装 Docker 和与容器配套的寒武纪驱动。运行 `cnmon` 查看显卡，再从寒武纪或公司提供的渠道获取下面的 PyTorch 基础镜像。先把 `IMAGE_TAR` 设为实际收到的镜像文件路径。

```bash
cnmon
IMAGE=cambricon-base/pytorch:v26.06.0-torch2.11.0-torchmlu1.33.1-ubuntu24.04-py312
# 首次导入镜像时，先设置 IMAGE_TAR，再执行下一行
sudo docker load -i "${IMAGE_TAR:?请先设置镜像 tar 文件路径}"
sudo docker image inspect "$IMAGE" --format '{{.Id}}'
```

实验使用的基础镜像 ID 为 `sha256:13220534102365476f79aa447f4bf6d99900b0eb5ecdb93cda56b8e97a0c8e3a`，包含 Python 3.12、PyTorch 2.11.0 和 torch_mlu 1.33.1。已有相同镜像时可跳过 `docker load`。如果公司通过镜像仓库提供镜像，用给出的地址执行 `docker pull`，并将 `IMAGE` 设为拉取后的标签。

如果已经按 README 克隆了项目，进入 `up-work` 后直接执行第 2 节。

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
```

## 2. 启动容器

在 `up-work` 目录执行。`DATA_DIR` 下可放多个数据集，`WEIGHTS_DIR` 用来存放已有的 UP 权重，从头训练时留空即可。`CARDS` 填 `cnmon` 里四张空闲卡的编号，进入容器后依次对应 `mlu:0` 到 `mlu:3`。

```bash
DATA_DIR="$PWD/data"
WEIGHTS_DIR="$PWD/weights"
CARDS=(0 1 2 3)
mkdir -p "$DATA_DIR" "$WEIGHTS_DIR"

DEVICES=(--device /dev/cambricon_ctl)
for logical in "${!CARDS[@]}"; do
  physical=${CARDS[$logical]}
  DEVICES+=(--device "/dev/cambricon_dev$physical:/dev/cambricon_dev$logical")
  DEVICES+=(--device "/dev/cambricon_ipcm$physical:/dev/cambricon_ipcm$logical")
done

sudo docker run -it --name up-mlu590 --shm-size=64g --ulimit nofile=65536:65536 \
  "${DEVICES[@]}" \
  --mount "type=bind,src=$PWD,dst=/work" \
  --mount "type=bind,src=$DATA_DIR,dst=/datasets,readonly" \
  --mount "type=bind,src=$WEIGHTS_DIR,dst=/weights,readonly" \
  -w /work/UP-MultiVendor -e PLATFORM=cambricon_mlu \
  "$IMAGE" bash
```

## 3. 在容器内安装 UP

```bash
source /torch/venv3/pytorch/bin/activate
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python -m pip install -r requirements/runtime.txt 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
UP_BUILD_PLATFORM=auto python -m pip install --no-build-isolation --no-deps -e .
python -c 'import torch, torch_mlu; print(torch.__version__, torch_mlu.__version__, torch.mlu.device_count(), torch.mlu.get_device_name(0))'
```

退出容器后，可用 `sudo docker start -ai up-mlu590` 重新进入，再执行 `cd /work/UP-MultiVendor && source /torch/venv3/pytorch/bin/activate` 激活环境。首次安装依赖需要能连到配置的软件源。

## 4. 选择任务，准备数据

在容器内创建本次实验目录。

```bash
UP_ROOT=/work/UP-MultiVendor
mkdir -p /work/runs
RUN=$(mktemp -d /work/runs/run.XXXXXX)
cd "$RUN"
```

选择一份任务 YAML，按其 `dataset` 配置放置数据和标注。以下两组设置任选一组。

**目标检测示例**　下载 COCO 2017，将 `train2017/`、`val2017/` 和 `annotations/` 放到项目的 `data/coco/` 下，容器里对应 `/datasets/coco`。

YOLOX-S 的配置通过当前目录下的 `coco/` 读取数据。[COCO 下载页](https://cocodataset.org/#download)

```bash
CONFIG="$UP_ROOT/configs/det/yolox/yolox_small.yaml"
ln -s /datasets/coco "$RUN/coco"
IMAGES=/datasets/coco/val2017
ANNOTATIONS=/datasets/coco/annotations/instances_val2017.json
EVALUATOR=coco
```
DETR-R50 的配置通过当前目录下的 `coco/` 读取数据。
```bash
CONFIG="$UP_ROOT/configs/det/detr/detr_r50.yaml"
export COCO_ROOT=/datasets/coco
export DETR_SOURCE="$UP_ROOT/up/tasks/det/plugins/detr/official"
IMAGES="$COCO_ROOT/val2017"
ANNOTATIONS="$COCO_ROOT/annotations/instances_val2017.json"
EVALUATOR=coco
```

YOLO26s 的配置通过当前目录下的 `coco/` 读取数据。

首次运行先在容器里按项目 README 执行以下命令:
```bash
git -C /work clone --depth 1 https://github.com/jingfengou/up-model-verify.git
UP_BENCH_ROOT=/work bash /work/up-model-verify/scripts/main_experiment.sh prepare yolo26-det
python -m pip install --no-deps -r "$UP_ROOT/requirements/yolo26.txt"
```
下一步执行以下指令：
```bash
CONFIG="$UP_ROOT/configs/det/yolo26/yolo26s.yaml"
export COCO_YOLO_YAML="$COCO_DIR/coco.yaml"
export YOLO26_DETECT_SOURCE=/work/yolo26-detect-557e95b
export OBJECTS365_WEIGHTS="$WORK_DIR/weights/yolo26s-objv1-150.pt"
export YOLO_CONFIG_DIR="$RUN/yolo-settings" YOLO_AUTOINSTALL=false
mkdir -p "$YOLO_CONFIG_DIR/Ultralytics"
IMAGES="$COCO_DIR/images/val2017"
ANNOTATIONS="$COCO_DIR/annotations/instances_val2017.json"
EVALUATOR=coco
```

**图像分类示例**　将 ImageNet-1K 放到项目的 `data/imagenet/` 下，容器里对应 `/datasets/imagenet`。

ResNet50 的配置读取 `train/`、`val/` 和 `meta/` 下的训练、验证列表。每行标注为相对图片路径和类别编号。

```bash
CONFIG="$UP_ROOT/configs/cls/resnet/res50.yaml"
export UP_IMAGENET_ROOT=/datasets/imagenet UP_FAIR_OUTPUT_ROOT="$RUN/outputs"
IMAGES="$UP_IMAGENET_ROOT/val"
ANNOTATIONS="$UP_IMAGENET_ROOT/meta/val.txt"
EVALUATOR=imagenet
```

使用自己的数据集时，在任务 YAML 中配置读取方式、训练与验证路径、类别数及类别映射。将 `CONFIG` 指向这份 YAML，`IMAGES` 指向验证图片目录，`ANNOTATIONS` 指向与评测器匹配的标注。`python -m up eval --help` 可以查看已注册的评测器。[自定义评测器](../FRAMEWORK.md#离线评分)

## 5. 训练

`NG` 为训练卡数，此处以四卡为例。每卡 batch、轮数和学习率取自所选 YAML。

```bash
NG=4
python -m up train --config "$CONFIG" --ng "$NG" --launch pytorch \
  --opts runtime.platform "$PLATFORM" \
  saver.save_dir "$RUN/outputs/checkpoints" saver.results_dir "$RUN/outputs/results"
```

## 6. 推理

用训练得到的权重预测整个验证集。已有 UP 权重时，可跳过训练，将 `CHECKPOINT` 指向 `/weights/` 下与模型匹配的文件。从头训练时，直接使用这次运行生成的 `ckpt_best.pth`。

```bash
CHECKPOINT="${CHECKPOINT:-$RUN/outputs/checkpoints/ckpt_best.pth}"
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch \
  --ckpt "$CHECKPOINT" --img_path "$IMAGES" --batch-size 8 \
  --output "$RUN/val.jsonl" --opts runtime.platform "$PLATFORM"
```
ResNet-50推理指令：
```bash
CONFIG=/work/UP-MultiVendor/configs/cls/resnet/res50.yaml
CHECKPOINT=/weights/resnet50/ckpt_best.pth

export UP_IMAGENET_ROOT=/datasets/imagenet
IMAGES="$UP_IMAGENET_ROOT/val"
ANNOTATIONS="$UP_IMAGENET_ROOT/meta/val.txt"

RUN=$(mktemp -d /work/runs/resnet50-eval.XXXXXX)
export UP_FAIR_OUTPUT_ROOT="$RUN/outputs"

python -m up inference --config "$CONFIG" --ng 1 --launch pytorch \
  --ckpt "$CHECKPOINT" --img_path "$IMAGES" --batch-size 8 \
  --output "$RUN/val.jsonl" --opts runtime.platform "$PLATFORM"
```

DETR-R50推理指令：
```bash
RUN=$(mktemp -d /work/runs/detr-r50-eval.XXXXXX)
export COCO_ROOT=/datasets/coco
export DETR_SOURCE="$UP_ROOT/up/tasks/det/plugins/detr/official"

python -m up inference \
  --config "$UP_ROOT/configs/det/detr/detr_r50.yaml" --ng 1 --launch pytorch \
  --ckpt /weights/detr-r50/ckpt_best.pth \
  --img_path "$COCO_ROOT/val2017" --batch-size 8 \
  --output "$RUN/val.jsonl" --opts runtime.platform "$PLATFORM"
```
预测单张图片时，将 `--img_path` 换成图片路径，`--output` 换成 `"$RUN/single.jsonl"`。要保存可视化结果，在 `--opts` 前加上 `--vis_dir "$RUN/vis"`。

## 7. 评分

将整个验证集的预测和标注传给所选评测器。上面的检测示例计算 COCO AP，分类示例计算 Top-1 和 Top-5。评测器按文件名匹配预测和标注。跑 ImageNet-1K 全量评测时，`IMAGES` 指向整个 `val/`，预测中会保留类别子目录。

```bash
python -m up eval "$EVALUATOR" --predictions "$RUN/val.jsonl" --annotations "$ANNOTATIONS"
```
