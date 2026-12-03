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

精度取完整训练的验证结果。右侧两列另用四卡测十轮，每轮累加四张卡执行训练计算的秒数，再取十轮平均，数值越小越快。计时排除读文件、CPU 预处理、卡间通信和验证。比较 FP32 训练时，可用各卡实测的 FP32 矩阵乘吞吐做折算：`A100 等效卡秒 = 实测计算卡秒 ×（该卡矩阵乘吞吐 / A100 矩阵乘吞吐）`。[计时口径、折算示例与原始记录](https://github.com/jingfengou/up-model-verify/blob/269730f7a67c1ae97e188d352e565e4c639f325b/results/epoch-efficiency.md)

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

复现上表精度时，请使用[主实验复现指南](docs/platform/MAIN_EXPERIMENTS.md)。已有模型包可以直接[对一张图片做预测](docs/platform/RELEASE.md)。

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
