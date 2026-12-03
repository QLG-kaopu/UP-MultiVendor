# UP-MultiVendor

UP-MultiVendor 用同一套代码在不同厂商的加速卡上训练和运行图像分类、目标检测模型。它基于 [United Perception（UP）](https://github.com/ModelTC/United-Perception)。UP 用一份 YAML 描述模型、数据和训练方法，提供训练、验证和图片推理入口。本项目在此基础上加入设备适配，切换平台时可以沿用模型代码和任务配置。

卷积、矩阵乘法等标准运算直接使用厂商的 PyTorch。UP 的平台层负责选择设备、混合精度和多卡通信，并为检测框匹配、去重等专用操作选择实现。

![UP 共享训练、验证和推理入口。标准运算由厂商 PyTorch 执行，设备管理和专用算子按平台选择实现。](docs/platform/images/platform-architecture.svg)

## 适配结果

NVIDIA 和沐曦 C500 已完成以下五项训练。分类报告 ImageNet-1K 验证集的 Top-1 准确率，检测报告 COCO val2017 的框检测 AP（IoU 0.50–0.95）。

| 模型 | 指标 | NVIDIA 精度 | C500 精度 | A800 计算卡秒/轮 | C500 计算卡秒/轮 |
| --- | --- | ---: | ---: | ---: | ---: |
| ResNet50（FAIR） | Top-1 | 75.448%（A800） | 75.432% | 2,655.6 | 2,360.3 |
| YOLOX-S | AP | 39.345（A800） | 39.406 | 584.3 | 903.0 |
| YOLO26s 检测 | AP | 47.310（A100） | 47.037 | 627.9 | 790.1 |
| YOLO26s 分类 | Top-1 | 75.232%（A100） | 75.172% | 547.9 | 646.9 |
| DETR R50 | AP | 39.514（A800） | 39.628 | 5,602.3 | 4,768.1 |

精度取完整训练后的验证结果。效率另用四卡测十轮，每轮累加四张卡执行训练计算的秒数，再取平均，数值越小越快。数据读取、卡间通信和验证耗时均排除在外。[实验环境、训练配置、复现命令和原始数据](https://github.com/jingfengou/up-model-verify/tree/269730f7a67c1ae97e188d352e565e4c639f325b)

## Quickstart

### 在沐曦 C500 或寒武纪 MLU590 上训练 ResNet50

先进入相应的 Linux 环境，安装匹配的驱动、SDK、PyTorch 和 TorchVision。C500 使用 MACA PyTorch 和 cuBridge；MLU590 使用 Neuware 和 `torch_mlu`。MLU590 已接入训练入口，真机训练待验证。

```bash
git clone https://github.com/jingfengou/UP-MultiVendor.git
cd UP-MultiVendor
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

在 **C500** 环境中选择平台并编译一次 UP 算子：

```bash
PLATFORM=metax_cuda
UP_BUILD_PLATFORM=metax_cuda MAX_JOBS=2 python setup.py build_ext --inplace
```

在 **MLU590** 环境中选择平台：

```bash
PLATFORM=cambricon_mlu
```

两端从仓库根目录运行同一条单卡训练命令。按[示例配置](configs/cls/resnet/res50.yaml)将 ImageNet-1K 放在 `images/train/` 和 `images/val/` 下，`images/meta/train.txt` 和 `images/meta/val.txt` 每行填写相对对应目录的图片路径、一个空格和从 0 开始的类别编号。

```bash
python -m up train --ng 1 --config configs/cls/resnet/res50.yaml \
  --opts runtime.platform "$PLATFORM" \
    saver.save_dir "runs/$PLATFORM/checkpoints" saver.results_dir "runs/$PLATFORM/results"
```

复现上表精度时，请使用[五项实验各自的训练配置和验证命令](docs/platform/TRAINING.md)。已有模型包可以直接[对一张图片做预测](docs/platform/RELEASE.md)。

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
