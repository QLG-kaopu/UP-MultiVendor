# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练与推理。框架将显卡平台、数据、模型和任务目标解耦，通过 YAML 配置进行组合。

![厂商平台、数据集、模型配置和任务类型均可扩展。图中勾选沐曦 C500、COCO 2017、YOLOX-S 和目标检测，箭头将所选项汇入一份 YAML 配置，由此构建 BaseRunner，用于训练或验证集推理。](docs/platform/images/up-framework.png)

## 适配结果

| 模型 | 验证指标 | NVIDIA 精度 | C500 精度（相对 NVIDIA） | C500 训练效率（FP32 矩阵 30 TFLOP/s，A800 = 100%） |
| --- | --- | ---: | ---: | ---: |
| ResNet50（FAIR） | ImageNet-1K Top-1 | 75.448%（A800） | 75.432%（−0.021%） | 73.1% |
| YOLOX-S | COCO AP | 39.336（A800） | 39.406（+0.177%） | 42.1% |
| YOLO26s 检测 | COCO AP | 47.310（A100） | 47.037（−0.576%） | 51.7% |
| YOLO26s 分类 | ImageNet-1K Top-1 | 75.232%（A100） | 75.172%（−0.080%） | 55.0% |
| DETR R50 | COCO AP | 39.514（A800） | 39.628（+0.288%） | 76.4% |

[具体实验情况](docs/platform/MAIN_EXPERIMENTS.md)

## Quickstart

### 安装

```bash
mkdir -p up-work && cd up-work
git clone --branch codex/readme-platform-guide --single-branch https://github.com/jingfengou/UP-MultiVendor.git
```

**沐曦 C500 · 实验镜像**（宿主机已装 MACA 3.8.1 配套驱动）

```bash
docker run --rm -it --device=/dev/dri --device=/dev/mxcd --group-add video --shm-size=16g \
  -v "$PWD:/work" -w /work/UP-MultiVendor -e PLATFORM=metax_cuda \
  -e CUDA_HOME=/opt/maca/tools/cu-bridge -e CUDA_VISIBLE_DEVICES=0,1,2,3 \
  cr.metax-tech.com/public-library/maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64 bash
```

```bash
# 在容器内执行
apt-get update && apt-get install -y git curl unzip util-linux build-essential libgl1 libglib2.0-0t64 ca-certificates
/opt/conda/bin/python3 -m venv --system-site-packages .venv-metax_cuda
```

**NVIDIA A800 / A100 · 本机环境**（Ubuntu 24.04，已装 CUDA Toolkit 12.6）

```bash
cd UP-MultiVendor
export PLATFORM=nvidia CUDA_HOME=/usr/local/cuda CUDA_VISIBLE_DEVICES=0,1,2,3
sudo apt-get update && sudo apt-get install -y python3.12-venv python3.12-dev build-essential curl unzip util-linux libgl1 libglib2.0-0t64
python3.12 -m venv .venv-nvidia
```

**寒武纪 MLU590 · 镜像与环境**

**昇腾 910B · 镜像与环境**

**安装 UP**（NVIDIA 与沐曦共用）

```bash
source ".venv-$PLATFORM/bin/activate"
TASK=yolox-s  # 可选 yolox-s / resnet50 / yolo26-det / yolo26-cls / detr
bash scripts/main_experiment.sh install "$TASK"
```

安装脚本读取 [requirements](requirements/runtime.txt)，通过 [setup.py](setup.py) 安装 UP 并编译平台算子。

### 训练（NVIDIA / 沐曦 C500）

```bash
# 分类任务先用已获 ImageNet-1K 访问权限的账号执行 hf auth login
bash scripts/main_experiment.sh prepare "$TASK"       # 下载数据并准备任务依赖
bash scripts/main_experiment.sh run "$TASK" accuracy  # 四卡训练并验证
```

### 新平台适配

- **运行时**用 `register_backend()` 注册设备和通信后端，按平台需要适配 `set_device()`、`configure_dnn()`、`sync_batch_norm()`。
- **专用算子**按模型需要实现 `overlap()`、`naive_nms()`、`roi_align()` 等，用 `register_native_ops()` 注册。

[接入指南](docs/platform/ADDING_VENDOR.md) · [寒武纪 MLU590](up/platform/cambricon_mlu/README.md) · [昇腾 910B](up/platform/ascend_npu/README.md)

## 引用

引用本项目时，请注明实验使用的 Git 提交，以便读者找到相同版本。

```bibtex
@misc{up_multivendor,
  title = {{UP-MultiVendor}},
  howpublished = {\url{https://github.com/jingfengou/UP-MultiVendor}}
}
```

## 许可证

本仓库使用 [Apache License 2.0](LICENSE)。外部模型和依赖的许可见[来源与许可](docs/platform/ARCHITECTURE.md#来源与许可)。
