# 主实验复现指南

在一台有四张同型号卡的 Linux 机器上，选一项任务，准备数据，训练到规定轮数，然后用最佳权重复测。以下命令使用 Bash。首次运行需要联网，数据和训练产物都保存在宿主机目录中。

## 主实验结果与配置

配置链接就是脚本实际加载的 YAML，包含数据集、预处理、模型、优化器和验证设置。表中 batch 写作「卡数 × 每卡图片数」。分类指标是 ImageNet-1K 验证集 Top-1，检测指标是 COCO val2017 框检测 AP50:95（0–100）。

| 任务名与训练配置 | 数据与配方 | 官方精度 | 改版 UP · NVIDIA | 改版 UP · C500 | 作者源码复跑 |
| --- | --- | ---: | ---: | ---: | ---: |
| FAIR ResNet50 · [`resnet50`](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K，4×64，Nesterov SGD，LR 0.1，第 30、60 轮后 ×0.1，90 轮，FP32，seed 0，224 单中心裁剪 | 75.5% | 75.448%（A800） | **75.432%（−0.021%）** | 75.746% |
| YOLOX-S · [`yolox-s`](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017，4×16，Nesterov SGD，目标 LR 0.01，300 轮，AMP | 40.5 AP | 39.336 AP（A800） | **39.406 AP（+0.177%）** | 40.630 AP |
| YOLO26s 检测 · [`yolo26-det`](../../configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | COCO 2017，4×32，MuSGD，LR 0.00038，Objects365v1 权重微调 70 轮，AMP | 47.8 AP | 47.310 AP（A100） | **47.037 AP（−0.576%）** | 47.308 AP |
| YOLO26s 分类 · [`yolo26-cls`](../../configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K，4×64，MuSGD，LR 0.1，200 轮，AMP | 76.0% | 75.232%（A100） | **75.172%（−0.080%）** | 75.222% |
| DETR R50 · [`detr`](../../configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO 2017，4×8，AdamW，LR 1e-4（骨干 1e-5），150 轮，FP32 | 39.5 AP | 39.514 AP（A800） | **39.628 AP（+0.288%）** | 39.819 AP |

C500 括号内为同一任务的精度相对差 `100 × (C500 − 改版 UP NVIDIA) / 改版 UP NVIDIA`，用原始分数计算后取三位小数。YOLOX-S 两端均为全局 batch 64，表中取训练期间最佳 EMA 验证成绩，A800 第 289 轮、C500 第 292 轮。

## 1. 下载仓库，进入平台环境

在宿主机的可写目录执行。以下以 YOLOX-S 为例，换任务时把第 2 步的 `TASK` 改为表中对应的任务名。

```bash
mkdir -p up-reproduction && cd up-reproduction
git clone --branch codex/readme-platform-guide --single-branch https://github.com/jingfengou/UP-MultiVendor.git
```

**NVIDIA A800 / A100** 使用兼容 CUDA 12.6 的宿主机驱动和 NVIDIA Container Toolkit。下面由 CUDA 12.6 开发镜像提供编译器，`install` 从 cu126 wheel 源安装 PyTorch 2.10.0 和 TorchVision 0.25.0。

```bash
docker run --rm -it --gpus all --shm-size=16g \
  -v "$PWD:/work" -w /work/UP-MultiVendor \
  -e PLATFORM=nvidia -e CUDA_HOME=/usr/local/cuda \
  nvidia/cuda:12.6.3-devel-ubuntu24.04 bash
```

**沐曦 C500** 使用与 MACA 3.8.1 配套的宿主机驱动。镜像已经包含 mcPyTorch `2.10.0+metax3.8.1.0`、TorchVision `0.25.0+metax3.8.1.0` 和 cuBridge。若镜像仓提示权限不足，先用厂商授权账号执行 `docker login cr.metax-tech.com`。

```bash
docker run --rm -it --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  -v "$PWD:/work" -w /work/UP-MultiVendor \
  -e PLATFORM=metax_cuda -e CUDA_HOME=/opt/maca/tools/cu-bridge \
  cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64 bash
```

## 2. 激活环境，安装所选任务的依赖

以下命令在选定的容器内执行。将 `CUDA_VISIBLE_DEVICES` 设成实际分配的四张卡。每个平台和任务各有一个虚拟环境，保存在宿主机 `venvs/` 下。用同一镜像新开容器时，重新安装下面的系统依赖并设置环境变量，然后用同一路径的 `activate` 激活已有环境。

```bash
set -euo pipefail
export TASK=yolox-s
export CUDA_VISIBLE_DEVICES=0,1,2,3
export UP_BENCH_ROOT=/work/up-bench
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y git curl unzip util-linux build-essential libgl1 libglib2.0-0t64 python3.12-dev python3.12-venv ca-certificates
VENV="/work/venvs/$PLATFORM-$TASK"
if [[ $PLATFORM == metax_cuda ]]; then
  /opt/conda/bin/python3 -m venv --system-site-packages "$VENV"
else
  /usr/bin/python3.12 -m venv "$VENV"
fi
source "$VENV/bin/activate"
bash scripts/main_experiment.sh install "$TASK"
python -c 'import torch; print(torch.__version__, torch.cuda.device_count()); assert torch.cuda.device_count() == 4'
```

所有任务共用 [runtime.txt](../../requirements/runtime.txt)。两个分类任务另用 [imagenet-data.txt](../../requirements/imagenet-data.txt) 下载和读取 ImageNet；两个 YOLO26 任务在准备数据时另装 [yolo26.txt](../../requirements/yolo26.txt) 及各自固定版本的 Ultralytics。DETR 直接加载固定的 Meta 源码。启动器按 `PLATFORM` 编译 UP 原生算子。

## 3. 下载数据，开始四卡训练

仅 `resnet50` 和 `yolo26-cls` 需先在 [ILSVRC/imagenet-1k](https://huggingface.co/datasets/ILSVRC/imagenet-1k) 接受数据使用条款，再在已激活的环境中执行 `hf auth login`。三个 COCO 任务可直接执行以下两行。

```bash
bash scripts/main_experiment.sh prepare "$TASK"
bash scripts/main_experiment.sh run "$TASK"
```

| 选择的任务 | `prepare` 下载什么 | 在 `$UP_BENCH_ROOT` 下的位置 |
| --- | --- | --- |
| `resnet50`、`yolo26-cls` | ImageNet-1K 训练和验证分片，保留原始图片字节并生成同一套零起始类标。两个任务共享 1,281,167 张训练图和 50,000 张验证图 | `data/imagenet/{train,val}/0000…0999/`，FAIR 额外读取 `data/imagenet/meta/{train,val}.txt` |
| `yolox-s`、`detr`、`yolo26-det` | COCO 2017 训练图、5,000 张验证图及 instances 标注。YOLO26 检测另下载多边形标签、划分清单和 Objects365v1 初始化权重 | `data/coco/images/{train2017,val2017}/`、`data/coco/annotations/`；YOLO26 检测另用 `data/coco/coco.yaml`、`data/coco/labels/`、`weights/yolo26s-objv1-150.pt` |

准备目录需能同时容纳下载缓存、解包后的图片和训练 checkpoint。FAIR、YOLOX-S、YOLO26s 分类从头训练；DETR 自动缓存 TorchVision 的 ResNet50 ImageNet V1 骨干权重。两项 YOLO26 都会下载 `yolo11n.pt`，用于 AMP 自检。外部源码和权重按任务复用。

## 4. 读取结果

[`main_experiment.sh`](../../scripts/main_experiment.sh) 打印 `Run directory`。其中 `train.log` 对应四卡[训练](../../scripts/train.sh)，`eval.log` 对应用同一 YAML 对 `outputs/checkpoints/ckpt_best.pth` 所做的独立[验证](../../scripts/evaluate.sh)。新运行各用独立目录，可在宿主机的 `up-bench/runs/<平台>/` 下查找结果。

| 任务 | 与主表对照的指标 |
| --- | --- |
| `resnet50` | `outputs/results/metrics.json` 中验证 `top1` 的最大值，单位为 % |
| `yolox-s` | `outputs/results/metrics.json` 中最大的 `bbox.AP × 100`，为训练期间的最佳验证 AP；`eval.log` 记录独立复测 |
| `yolo26-det` | A100 读 `offline-ap.log` 的 `ap`（已经是 0–100）；C500 读 `eval.log` 的 `metrics/mAP50-95(B) × 100` |
| `yolo26-cls` | `eval.log` 的 `metrics/accuracy_top1 × 100` |
| `detr` | `eval.log` 的 `bbox.AP × 100` |

2026 年 12 月 3 日用上述 `evaluate` 入口、归档的最佳权重和完整 COCO val2017 独立复测 YOLOX-S，四卡 A800 为 39.331 AP，四卡 C500 为 39.401 AP。两者各比训练期间最佳验证低约 0.006 AP。

正式成绩来自完整训练。重新训练时，数据采样顺序、算子实现和断点恢复会影响末位数值。历史最佳权重尚未公开下载；已有自己训练的最佳权重时，激活对应环境并准备好数据，再执行以下命令。

```bash
bash scripts/main_experiment.sh evaluate "$TASK" /path/to/ckpt_best.pth
```

**作者源码**　[FAIR ResNet](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73) · [Megvii YOLOX](https://github.com/Megvii-BaseDetection/YOLOX/tree/419778480ab6ec0590e5d3831b3afb3b46ab2aa3) · [Ultralytics YOLO26 检测](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a) · [Ultralytics YOLO26 分类](https://github.com/ultralytics/ultralytics/tree/v8.4.0) · [Meta DETR](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0)
