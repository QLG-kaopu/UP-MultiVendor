# UP-MultiVendor

UP-MultiVendor 是基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception) 实现的多平台通用感知任务框架，支持图像分类和目标检测的训练、验证与推理。

我们沿用 UP 的组件化设计，用 YAML 配置数据如何读取和变换，以及模型由哪些组件组成。例如，[YOLOX-S](configs/det/yolox/yolox_small.yaml) 的骨干网络提取特征，特征融合网络整合不同尺度的信息，检测头的输出再交给该模型的后处理模块。

任务启动时，框架先选择显卡平台，再构建模型。各平台共用同一套模型代码。厂商运行时支持单卡运行和多卡协同，专用算子用于加速模型中的关键计算。

![UP-MultiVendor 架构。橙色表示启动时选择的显卡平台，其运行时支持单卡和多卡执行，专用算子用于加速关键计算。蓝色表示 UP 的任务组件，以 YOLOX-S 为例，数据读取与变换后依次经过骨干网络、特征融合、检测头和后处理。底部并列展示两种用途：训练学习模型参数，推理输出检测结果。](docs/platform/images/up-framework.png)

## 适配结果

NVIDIA 和沐曦 C500 已完成以下五项训练。分类报告 ImageNet-1K 验证集的 Top-1 准确率，检测报告 COCO val2017 的框检测 AP（IoU 0.50–0.95）。

| 模型 | 指标 | NVIDIA 精度 | C500 精度（相对 NVIDIA） | A800 计算卡秒/轮 | C500 计算卡秒/轮 |
| --- | --- | ---: | ---: | ---: | ---: |
| ResNet50（FAIR） | Top-1 | 75.448%（A800） | 75.432%（−0.021%） | 2,655.6 | 2,360.3 |
| YOLOX-S | AP | 39.336（A800，4×16） | 39.406（+0.177%） | 584.3 | 903.0 |
| YOLO26s 检测 | AP | 47.310（A100） | 47.037（−0.576%） | 627.9 | 790.1 |
| YOLO26s 分类 | Top-1 | 75.232%（A100） | 75.172%（−0.080%） | 547.9 | 646.9 |
| DETR R50 | AP | 39.514（A800） | 39.628（+0.288%） | 5,602.3 | 4,768.1 |

[复现五项主实验：平台镜像、数据下载、训练配置和结果读法](docs/platform/MAIN_EXPERIMENTS.md)

精度取完整训练的验证结果。右侧两列为四卡前十轮的平均计算卡秒，越小越快。[训练效率表与 FP32、FP16 折算方法](docs/platform/MAIN_EXPERIMENTS.md#训练效率)

## Quickstart

### 1. 安装

选择与宿主机驱动匹配的厂商镜像，镜像内需提供 Python 3.10+、PyTorch 和 TorchVision。

| 平台 | 镜像 | 选择说明 |
| --- | --- | --- |
| NVIDIA | [NVIDIA NGC · PyTorch](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/pytorch) | 选择与宿主机驱动兼容的版本，启动容器时传入 `--gpus all`。 |
| 沐曦 C500 | [沐曦软件下载](https://developer.metax-tech.com/softnova) · [本项目使用的镜像和启动命令](docs/platform/MAIN_EXPERIMENTS.md#1-下载仓库启动容器) | 使用带 mcPyTorch 和 cuBridge 的 `maca-pytorch:3.8.1.2-torch2.10-py312-ubuntu24.04-amd64`。 |
| 寒武纪 MLU590 | [寒武纪开发者社区](https://developer.cambricon.com/) · [PyTorch 版本配套表](https://github.com/Cambricon/torch_mlu#版本配套关系) | 选择支持 MLU590、带 Neuware 和 `torch_mlu` 的训练镜像。 |
| 昇腾 910B | [昇腾镜像仓库](https://www.hiascend.com/developer/ascendhub) | 选择适用于 910B 的 PyTorch 训练镜像，配套 CANN 和 `torch_npu`。 |

在 Linux 宿主机下载代码。

```bash
git clone --branch codex/readme-platform-guide --single-branch https://github.com/jingfengou/UP-MultiVendor.git
cd UP-MultiVendor
```

按厂商说明启动容器并映射显卡，在 `docker run` 中加入 `--shm-size=2g -v "$PWD:/work/UP-MultiVendor" -w /work/UP-MultiVendor`，然后在容器内的 Bash 安装 UP。已有厂商 PyTorch 环境也可直接在仓库根目录安装。UP 无需单独激活，如果 PyTorch 位于 Conda 或 venv 环境中，先激活该环境。

```bash
PLATFORM=nvidia  # 可切换为 nvidia / metax_cuda / cambricon_mlu / ascend_npu
python -m pip install "setuptools>=64" wheel -r requirements.txt
python -m pip install --no-build-isolation --no-deps -e .
if [ "$PLATFORM" = metax_cuda ]; then
  CUDA_HOME=/opt/maca/tools/cu-bridge UP_BUILD_PLATFORM=metax_cuda MAX_JOBS=2 \
    python setup.py build_ext --inplace
fi
```

### 2. Training

用同一条命令在单卡上训练 [ResNet50](configs/cls/resnet/res50.yaml)。下面用 scikit-learn 自带的手写数字数据做十分类，160 张训练、40 张验证。数据随安装依赖提供。

<details>
<summary>准备示例数据（首次运行，展开复制）</summary>

```bash
mkdir -p runs/quickstart
python - <<'PY'
from pathlib import Path
from PIL import Image
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

root = Path("runs/quickstart/images")
(root / "meta").mkdir(parents=True, exist_ok=True)
digits = load_digits()
train, val = train_test_split(range(len(digits.target)), train_size=160, test_size=40,
                              stratify=digits.target, random_state=42)
for split, indices in [("train", train), ("val", val)]:
    (root / split).mkdir(exist_ok=True)
    with (root / "meta" / f"{split}.txt").open("w") as manifest:
        for i in indices:
            name = f"{i}.png"
            pixels = (digits.images[i] * 255 / 16).astype("uint8")
            Image.fromarray(pixels).convert("RGB").save(root / split / name)
            print(name, digits.target[i], file=manifest)
PY
```

</details>

在刚才选好 `PLATFORM` 的同一终端，从仓库根目录执行。训练一轮后会自动验证。

```bash
(
  cd runs/quickstart || exit 1
  python -m up train --ng 1 --config ../../configs/cls/resnet/res50.yaml \
    --opts runtime.platform "$PLATFORM" \
      net.base_cls_head-kwargs.num_classes 10 \
      net.base_cls_postprocess-kwargs.cls_loss.kwargs.num_classes 10 \
      dataset.train.batch_sampler.kwargs.batch_size 8 \
      trainer.max_epoch 1 trainer.test_freq 1 trainer.save_freq 1 \
      saver.save_dir "$PLATFORM/checkpoints" saver.results_dir "$PLATFORM/results"
)
```

训练完成后，在 `runs/quickstart/<平台>/checkpoints/` 下可以看到 `ckpt_latest.pth` 和 `ckpt_best.pth`。这组命令已在 NVIDIA RTX 4090 和沐曦 C500 上跑完训练与验证，寒武纪 MLU590 和昇腾 910B 待真机验证。

复现上表精度请使用[四卡主实验配置与完整数据](docs/platform/MAIN_EXPERIMENTS.md)。已有模型包可以直接[对一张图片做预测](docs/platform/RELEASE.md)。

### 接入新的显卡

先注册厂商的 PyTorch 设备和通信后端，让 UP 能选卡并启动训练。再按目标模型补齐专用算子，例如 YOLOX-S 用 `overlap` 匹配候选框，用 `nms` 去掉重复检测框。设备接口、函数签名和单卡、多卡验证步骤见[厂商接入指南](docs/platform/ADDING_VENDOR.md)。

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
