# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![YAML 配置示例：选择沐曦 C500、COCO 2017、YOLOX-S 和目标检测，构建 BaseRunner](docs/platform/images/up-framework.png)

[中文使用指南](https://jingfengou.github.io/UP-MultiVendor/) · [各层接口与输入输出](docs/FRAMEWORK.md)

## 适配结果

| 模型 | 验证指标 | NVIDIA 精度 | C500 精度（相对 NVIDIA） | C500 首轮相对训练效率 |
| --- | --- | ---: | ---: | ---: |
| ResNet50（FAIR） | ImageNet-1K Top-1 | 75.448%（A800） | 75.432%（−0.021%） | 84.38% |
| YOLO26s | COCO AP | 47.310（A100） | 47.037（−0.576%） | 66.66% |
| DETR R50 | COCO AP | 39.514（A800） | 39.628（+0.288%） | 65.23% |

精度取自主实验的完整训练。效率按四卡同窗口的每步 GPU 计算耗时折算：作者源码 A800 步时 ÷ UP C500 步时 × 19.5/30（FP32 矩阵峰值比）。[具体实验情况](https://github.com/jingfengou/up-model-verify/blob/main/results/main-experiments.md)

## Quickstart

### 安装

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
```

**沐曦 C500** · 从沐曦开发者平台获取实验镜像。[C500 安装与运行指南](docs/platform/METAX_C500.md)

**NVIDIA** · 执行 `cd UP-MultiVendor`，在配有 CUDA Toolkit 的 PyTorch 环境中直接[安装 UP](#安装-up)。[新环境安装指南](docs/platform/NVIDIA.md)

**寒武纪 MLU590 · 镜像与环境**

**昇腾 910B** · 使用昇腾 CANN 8.5.0 官方镜像并安装配套 `torch-npu`。[昇腾 910B 安装与运行指南](docs/platform/ASCEND_910B.md)

#### 安装 UP

在仓库根目录、对应平台的 PyTorch 环境中执行。

```bash
python -m pip install -r requirements/runtime.txt 'numpy==1.26.4' packaging ninja wheel 'setuptools<81'
# 可选平台：nvidia、metax_cuda、ascend_npu、cambricon_mlu
export PLATFORM="${PLATFORM:-nvidia}"
UP_BUILD_PLATFORM=auto MAX_JOBS=2 python -m pip install --no-build-isolation --no-deps -e .
```

### 选择任务和数据集

在仓库根目录选择一份任务 YAML。以下示例使用四卡，数据目录可换成实际路径。

| 任务 | 配置 |
| --- | --- |
| 图像分类 | [ResNet50（FAIR）](configs/cls/resnet/res50.yaml) · [YOLO26s](configs/cls/yolo26/yolo26s.yaml) · [ViT-B/16](configs/cls/vision_transformer/vit_b16_224.yaml) |
| 目标检测 | [YOLOX-S](configs/det/yolox/yolox_small.yaml) · [YOLO26s](configs/det/yolo26/yolo26s.yaml) · [DETR R50](configs/det/detr/detr_r50.yaml) · [YOLO11s](configs/det/yolo11/yolo11s.yaml) |

DETR 和 YOLO26 的源码、数据及权重按实验指南准备。[数据与权重](https://github.com/jingfengou/up-model-verify/blob/main/configs/README.md) · [运行命令](https://github.com/jingfengou/up-model-verify/blob/main/results/main-experiments.md#安装与运行)

```bash
NG=4
UP_ROOT="$PWD"
DATA_DIR="$UP_ROOT/../data"
mkdir -p "$UP_ROOT/../runs"
RUN=$(mktemp -d "$UP_ROOT/../runs/run.XXXXXX")
```

**目标检测 · YOLOX-S**　下载 COCO 数据集到 `data/coco/`。[COCO 下载页](https://cocodataset.org/#download)

```bash
CONFIG="$UP_ROOT/configs/det/yolox/yolox_small.yaml"
ln -s "$DATA_DIR/coco" "$RUN/coco"
IMAGES="$DATA_DIR/coco/val2017"
ANNOTATIONS="$DATA_DIR/coco/annotations/instances_val2017.json"
EVALUATOR=coco
```

**图像分类 · ResNet50**　将 ImageNet-1K 放到 `data/imagenet/`。配置读取 `train/`、`val/` 和 `meta/{train,val}.txt`，每行标注为相对图片路径和类别编号。

```bash
CONFIG="$UP_ROOT/configs/cls/resnet/res50.yaml"
export UP_IMAGENET_ROOT="$DATA_DIR/imagenet" UP_FAIR_OUTPUT_ROOT="$RUN/outputs"
IMAGES="$UP_IMAGENET_ROOT/val"
ANNOTATIONS="$UP_IMAGENET_ROOT/meta/val.txt"
EVALUATOR=imagenet
```

### 训练

```bash
cd "$RUN"
python -m up train --config "$CONFIG" --ng "$NG" --launch pytorch --opts runtime.platform "$PLATFORM" \
  saver.save_dir "$RUN/outputs/checkpoints" saver.results_dir "$RUN/outputs/results"
```

### 单图推理

```bash
CHECKPOINT="$RUN/outputs/checkpoints/ckpt_best.pth"
IMAGE=$(find -L "$IMAGES" -type f \( -iname '*.jpg' -o -iname '*.jpeg' \) -print -quit)  # 可换成自己的图片
python -m up inference --config "$CONFIG" --ng 1 --launch pytorch --ckpt "$CHECKPOINT" --img_path "$IMAGE" \
  --output predictions/single.jsonl --vis_dir predictions --opts runtime.platform "$PLATFORM"
```

### 批量推理与评分

```bash
python -m up inference --config "$CONFIG" --ckpt "$CHECKPOINT" --img_path "$IMAGES" \
  --batch-size 8 --output predictions/val.jsonl --opts runtime.platform "$PLATFORM"
python -m up eval "$EVALUATOR" --predictions predictions/val.jsonl --annotations "$ANNOTATIONS"
```

### 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。
