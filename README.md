# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![厂商平台、数据集、模型配置和任务类型均可扩展。图中勾选沐曦 C500、COCO 2017、YOLOX-S 和目标检测，箭头将所选项汇入一份 YAML 配置，由此构建 BaseRunner，用于训练或验证集推理。](docs/platform/images/up-framework.png)

[框架架构与接口](docs/FRAMEWORK.md)

## 适配结果

| 模型 | 验证指标 | NVIDIA 精度 | C500 精度（相对 NVIDIA） | C500 效率（按 FP32 矩阵 30 TFLOP/s） | 910B2C 精度 | 910B2C 效率（相对 A800） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ResNet50（FAIR） | ImageNet-1K Top-1 | 75.448%（A800） | 75.432%（−0.021%） | 73.1% | 待测 | 1.171×（FP32 矩阵 25.8%） |
| YOLOX-S | COCO AP | 39.336（A800） | 39.406（+0.177%） | 42.1% | 待测 | 0.732×（FP16 矩阵 64.5%） |
| YOLO26s 检测 | COCO AP | 47.310（A100） | 47.037（−0.576%） | 51.7% | 待测 | 0.267×（FP16 矩阵 23.5%） |
| YOLO26s 分类 | ImageNet-1K Top-1 | 75.232%（A100） | 75.172%（−0.080%） | 55.0% | 待测 | 0.197×（FP16 矩阵 17.4%） |
| DETR R50 | COCO AP | 39.514（A800） | 39.628（+0.288%） | 76.4% | 待测 | 1.291×（FP32 矩阵 28.5%） |

[主实验结果与复现](docs/platform/MAIN_EXPERIMENTS.md)

## Quickstart

### 安装

```bash
mkdir -p up-work && cd up-work
git clone --depth 1 https://github.com/jingfengou/UP-MultiVendor.git
```

**沐曦 C500** · 先登录沐曦开发者平台获取实验镜像。[C500 安装与运行指南](docs/platform/METAX_C500.md) 包含容器启动、已有数据和权重挂载、训练及单图推理命令。

**NVIDIA A800 / A100 · 本机环境**（Ubuntu 24.04，`nvidia-smi` 可识别显卡）

```bash
cd UP-MultiVendor
export PLATFORM=nvidia CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.6}" CUDA_VISIBLE_DEVICES=0,1,2,3
admin=(); if (( EUID != 0 )); then admin=(sudo); fi
"${admin[@]}" apt-get update
"${admin[@]}" apt-get install -y python3.12-venv python3.12-dev build-essential curl unzip util-linux libgl1 libglib2.0-0t64
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]]; then
  curl -fsSLo /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
  "${admin[@]}" dpkg -i /tmp/cuda-keyring.deb
  "${admin[@]}" apt-get update && "${admin[@]}" apt-get install -y cuda-toolkit-12-6
fi
python3.12 -m venv .venv-nvidia
```

**寒武纪 MLU590 · 镜像与环境**

**昇腾 910B** · 使用 CANN 8.5.0 官方镜像并安装对应版本的 `torch` 与 `torch-npu`。[910B 安装与运行指南](docs/platform/ASCEND_910B.md) 包含宿主机检查、容器启动、已有数据和权重挂载、训练及单图推理命令。

**安装 UP**（NVIDIA、沐曦与昇腾共用）

```bash
source ".venv-$PLATFORM/bin/activate"
TASK=yolox-s  # 可选 yolox-s / resnet50 / yolo26-det / yolo26-cls / detr
bash scripts/main_experiment.sh install "$TASK"
```

安装脚本通过 [setup.py](setup.py) 编译平台算子。训练机访问 GitHub 较慢时，可[从联网机器传入源码](docs/platform/MAIN_EXPERIMENTS.md#复用源码包)。

### 训练（NVIDIA / 沐曦 C500 / 昇腾 910B）

```bash
# 分类任务先用已获 ImageNet-1K 访问权限的账号执行 hf auth login
bash scripts/main_experiment.sh prepare "$TASK"       # 下载数据并准备任务依赖
bash scripts/main_experiment.sh run "$TASK" accuracy  # 四卡训练并验证
```

### 图片推理（NVIDIA / 沐曦 C500 / 昇腾 910B）

`CHECKPOINT` 指向训练命令打印的运行目录下的 `outputs/checkpoints/ckpt_best.pth`。`IMAGE` 可以是单张图片或图片目录，结果写入 `predictions/`。

```bash
TASK=yolox-s  # yolox-s / resnet50 / yolo26-det / yolo26-cls / detr
CHECKPOINT=/path/to/ckpt_best.pth
IMAGE=/path/to/image.jpg

bash scripts/main_experiment.sh prepare-inference "$TASK"
CONFIG=$(bash scripts/main_experiment.sh config "$TASK")
bash scripts/inference.sh "$CONFIG" "$CHECKPOINT" "$IMAGE" \
  --vis_dir predictions --opts runtime.platform "$PLATFORM"
```

### 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md)

## 许可证

本仓库沿用 UP 的 [Apache License 2.0](LICENSE)。第三方许可见 [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics/blob/v8.3.225/LICENSE)、[YOLO26](https://github.com/ultralytics/ultralytics/blob/v8.4.0/LICENSE) 和 [DETR](up/tasks/det/plugins/detr/official/LICENSE)。
