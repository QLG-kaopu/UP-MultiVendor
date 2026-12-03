# 主实验复现指南

| 模型（官方源码） · `TASK`（训练 YAML） | 数据集 / 指标 | 卡数 × 每卡 batch · 训练配置 | 官方精度 | 改版 UP · NVIDIA | 改版 UP · C500 | 作者源码复跑 |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| [FAIR ResNet50](https://github.com/facebookarchive/fb.resnet.torch/tree/985e569d468d23baeef5b952954dcdf3c61c5e73) · [`resnet50`](../../configs/benchmarks/reference_aligned/resnet50_fair_native.yaml) | ImageNet-1K / 单中心裁剪 Top-1 | 4×64 · 90 轮，FP32，Nesterov SGD，LR 0.1 | 75.5% | 75.448%（A800） | 75.432%（−0.021%） | 75.746% |
| [YOLOX-S](https://github.com/Megvii-BaseDetection/YOLOX/tree/419778480ab6ec0590e5d3831b3afb3b46ab2aa3) · [`yolox-s`](../../configs/benchmarks/three_vendor/yolox_s_megvii_aligned.yaml) | COCO 2017 / AP50:95 | 4×16 · 300 轮，AMP，Nesterov SGD，目标 LR 0.01 | 40.5 AP | 39.336 AP（A800） | 39.406 AP（+0.177%） | 40.630 AP |
| [YOLO26s 检测](https://github.com/ultralytics/ultralytics/tree/557e95b99c24c5b0d4eb5973d5d54a20a799566a) · [`yolo26-det`](../../configs/benchmarks/reference_aligned/yolo26s_detect.yaml) | COCO 2017 / 端到端 AP50:95 | 4×32 · Objects365v1 微调 70 轮，AMP，MuSGD，LR 0.00038 | 47.8 AP | 47.310 AP（A100） | 47.037 AP（−0.576%） | 47.308 AP |
| [YOLO26s 分类](https://github.com/ultralytics/ultralytics/tree/v8.4.0) · [`yolo26-cls`](../../configs/benchmarks/reference_aligned/yolo26s_classify.yaml) | ImageNet-1K / Top-1 | 4×64 · 200 轮，AMP，MuSGD，LR 0.1 | 76.0% | 75.232%（A100） | 75.172%（−0.080%） | 75.222% |
| [DETR R50](https://github.com/facebookresearch/detr/tree/29901c51d7fe8712168b8d0d64351170bc0f83e0) · [`detr`](../../configs/benchmarks/reference_aligned/detr_r50.yaml) | COCO 2017 / AP50:95 | 4×8 · 150 轮，FP32，AdamW，LR 1e-4（骨干 1e-5） | 39.5 AP | 39.514 AP（A800） | 39.628 AP（+0.288%） | 39.819 AP |

C500 括号内的相对精度差 = `(C500 − 改版 UP NVIDIA) / 改版 UP NVIDIA × 100%`。

## 训练效率

以下计时均使用改版 UP。每轮累加四张 A800 或四张 C500 的训练计算内核时间，再取前十轮的平均值。卡秒越少，完成一轮所用的 GPU 计算时间越短。计时排除 CPU 读文件与预处理、卡间通信、独立内存复制、验证和保存。

| 任务 | 训练精度 | A800 卡秒/轮 | C500 卡秒/轮 | C500 / A800 计算速度比 | 相对效率 · FP32 实测 | 相对效率 · FP16 规格 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FAIR ResNet50 | FP32 | 2,655.6 | 2,360.3 | 1.125× | 72.7% | — |
| YOLOX-S | AMP | 584.3 | 903.0 | 0.647× | 41.8% | 84.1% |
| YOLO26s 检测 | AMP | 627.9 | 790.1 | 0.795× | 51.4% | 103.3% |
| YOLO26s 分类 | AMP | 547.9 | 646.9 | 0.847× | 54.7% | 110.1% |
| DETR R50 | FP32 | 5,602.3 | 4,768.1 | 1.175× | 75.9% | — |

**计算速度比** = A800 卡秒 ÷ C500 卡秒。**相对效率** = 计算速度比 ÷ 同口径单卡算力比（C500 / A800）。A800 自比为 100%，衡量绝对算力利用率还需要每轮实际执行的浮点运算量。

FP32 采用实测的严格 FP32 稠密矩阵乘吞吐（C500 29.6618、A800 19.1698 TFLOP/s）。三个 AMP 任务用同一次计时分别按 FP32 和 FP16 折算。例如 YOLOX-S 的速度比为 0.647×，按 FP32 折算为 41.8%，按 FP16 矩阵规格（C500 240、A800 312 TFLOP/s）折算为 84.1%。C500 的 FP16 数值来自整机厂，稠密性和累加精度仍待沐曦确认。

[逐卡计时、算力来源与完整折算表](https://github.com/jingfengou/up-model-verify/blob/2989a91e4aefe4eea5797af0d068958916999c1b/results/epoch-efficiency.md) · [运行环境与命令](https://github.com/jingfengou/up-model-verify/blob/2989a91e4aefe4eea5797af0d068958916999c1b/README.md#安装与运行) · [效率实验配置示例](https://github.com/jingfengou/up-model-verify/blob/2989a91e4aefe4eea5797af0d068958916999c1b/configs/resnet50-fair-efficiency.yaml)

## 1. 下载仓库，启动容器

```bash
mkdir -p up-reproduction && cd up-reproduction
git clone --branch codex/readme-platform-guide --single-branch https://github.com/jingfengou/UP-MultiVendor.git
```

**NVIDIA A800 / A100**（宿主机需支持 CUDA 12.6，并安装 NVIDIA Container Toolkit）

```bash
docker run --rm -it --gpus all --shm-size=16g \
  -v "$PWD:/work" -w /work/UP-MultiVendor \
  -e PLATFORM=nvidia -e CUDA_HOME=/usr/local/cuda -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  nvidia/cuda:12.6.3-devel-ubuntu24.04 bash
```

**沐曦 C500**（宿主机需 MACA 3.8.1 配套驱动；镜像需要授权时先运行 `docker login cr.metax-tech.com`）

```bash
docker run --rm -it --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  -v "$PWD:/work" -w /work/UP-MultiVendor \
  -e PLATFORM=metax_cuda -e CUDA_HOME=/opt/maca/tools/cu-bridge -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64 bash
```

**其他已接入的显卡**：用厂商镜像和设备参数启动四卡容器，挂载 `-v "$PWD:/work"`，设置 `-w /work/UP-MultiVendor`，用 `-e PLATFORM=平台注册名` 选择后端。[新显卡接入指南](ADDING_VENDOR.md)

## 2. 在容器内激活环境、安装依赖

```bash
set -euo pipefail
export TASK=yolox-s  # 换任务时填写表中 TASK
export UP_BENCH_ROOT=/work/up-bench
VENV="/work/venvs/$PLATFORM-$TASK"

# 上述 Ubuntu 24.04 镜像使用以下系统包
apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y \
  git curl unzip util-linux build-essential libgl1 libglib2.0-0t64 python3.12-dev python3.12-venv ca-certificates
```

按实际显卡执行一行，再激活环境。

| 显卡 | 创建环境 |
| --- | --- |
| NVIDIA A800 / A100 | `/usr/bin/python3.12 -m venv "$VENV"` |
| 沐曦 C500 | `/opt/conda/bin/python3 -m venv --system-site-packages "$VENV"` |
| 其他已接入平台 | `python3 -m venv --system-site-packages "$VENV"`（使用已安装厂商 Torch、TorchVision 和适配插件的 Python） |

```bash
source "$VENV/bin/activate"
bash scripts/main_experiment.sh install "$TASK"
```

依赖文件按任务自动安装。全部任务用 [runtime.txt](../../requirements/runtime.txt)，分类另用 [imagenet-data.txt](../../requirements/imagenet-data.txt)，YOLO26 另用 [yolo26.txt](../../requirements/yolo26.txt)。

## 3. 下载数据并训练

```bash
bash scripts/main_experiment.sh prepare "$TASK"
bash scripts/main_experiment.sh run "$TASK"
```

数据在宿主机 `up-reproduction/up-bench/data/` 下。分类任务共用 `imagenet/{train,val}/`，检测任务共用 `coco/images/` 和 `coco/annotations/`。`prepare` 同时下载所选任务需要的标签和预训练权重。

## 4. 查看结果

[`run`](../../scripts/main_experiment.sh) 训练结束后自动验证最佳权重。日志和指标保存在终端打印的 `Run directory` 下。

| 任务 | 文件 | 与主表对照的指标 |
| --- | --- | --- |
| `resnet50` | `outputs/results/metrics.json` | 最大 `top1`（%） |
| `yolox-s` | `outputs/results/metrics.json` | 最大 `bbox.AP` × 100 |
| `yolo26-det` | NVIDIA 用 `offline-ap.log`，C500 用 `eval.log` | NVIDIA 用 `ap`，C500 用 `metrics/mAP50-95(B)` × 100 |
| `yolo26-cls` | `eval.log` | `metrics/accuracy_top1` × 100 |
| `detr` | `eval.log` | `bbox.AP` × 100 |

YOLOX-S 主表取训练期间最佳 EMA 验证成绩。用各平台最佳权重独立复测，A800 为 39.331 AP，C500 为 39.401 AP。
