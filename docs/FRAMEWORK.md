# 框架架构与接口

UP-MultiVendor 用同一套组件在不同显卡上训练分类和检测模型。训练配方描述数据、网络、优化器和验证方法。运行时负责把张量和进程放到选定的设备上。应用可以加载训练 checkpoint，也可以直接加载导出的 TorchScript 模型包。发布包支持常驻进程，调用方逐张发送图片并读取预测。

```mermaid
flowchart TD
    cfg["任务 YAML"] --> runner["BaseRunner"]
    cfg --> runtime["RuntimeBackend"]
    runtime --> device["厂商 Torch、通信库和专用算子"]
    runner --> data["DataLoader 读取并变换样本"]
    data --> model["ModelHelper 组合模型组件"]
    model -.-> runtime
    model --> train["训练损失、反向和参数更新"]
    train --> ckpt["Checkpoint"]
    model --> val["验证批次输出"]
    val --> metric["任务评测器"]
    metric --> best["验证指标与最佳权重选择"]
    ckpt --> native["原生推理接口"]
    cfg -->|inference| native
    ckpt --> package["模型打包工具"]
    package --> service["Predictor 图像推理"]
    service --> records["逐图 JSON 响应"]
```

## 训练框架

| 层级 | 接口 | 输入、输出与扩展位置 |
| --- | --- | --- |
| 配置 | `load_yaml(path, cfg_type="up")`、`merge_opts_into_cfg(opts, cfg)` | YAML 解析为配置字典。启动参数 `--opts` 覆盖指定配置项。数据目录、每卡 batch 和训练轮数属于任务配方。[配置加载](../up/utils/general/yaml_loader.py) |
| 注册与构建 | `Registry.register(name)`、`Registry.build(cfg)` | 以 `type` 查找实现，以 `kwargs` 构造实例。新增网络、数据集或指标时，在对应注册表注册，由 YAML 选择。[注册表](../up/utils/general/registry.py) |
| 数据 | `builder.build_dataloader()`、`loader.get_epoch_size()` | 返回可迭代的 loader，每次产生一个批次字典。普通 UP 图像模型读取 `image`，YOLO26 读取 `img`，DETR 读取 `samples` 和 `targets`。数据增强、采样和批次组装由配方选择。[DETR 数据适配](../up/tasks/det/plugins/detr/data/data_builder.py) |
| 模型 | `ModelHelper.forward(batch)` | 按配置顺序调用子模块，把各模块输出合入批次字典。训练读取损失项，预测读取任务输出。例如 DETR 的 `official_predictions` 是按原图尺寸解码的框、分数与类别。[模型组合](../up/models/model_helper.py) |
| 训练调度 | `BaseRunner(config, work_dir="./", training=True)`、`train()`、`evaluate()` | 构建模型、数据和优化器，控制梯度更新、EMA、验证和保存。`evaluate()` 在主进程返回指标，指标的比较键用于选择最佳权重。[Runner](../up/runner/base_runner.py) |
| 设备与通信 | `setup_runtime(config, opts=None, *, purpose="training")`、`set_device(local_rank)` | 前者选取后端，后者绑定进程与设备。`runtime.device` 用于张量迁移，`runtime.amp` 提供混合精度，`dist_backend` 指定通信后端。[运行时](../up/runtime/backend.py) |
| 专用算子 | `register_native_ops(platform, factory)`、`runtime.native_ops` | 平台实现按统一签名接收张量、返回结果。`overlap(b1, b2, mode="IoU")` 计算框重叠，`naive_nms(dets, thresh, *, offset)` 返回保留索引。坐标约定、dtype、空输入和梯度要求见[算子接口](../up/platform/native.py)和[新平台接入指南](platform/ADDING_VENDOR.md)。 |

## 图像推理

`scripts/inference.sh` 调用 `load_yaml(..., for_inference=True)`。主实验 YAML 的 `inference` 段复用模型和验证预处理，只展开这一段引用的环境变量。其他配方可继续使用原有的整份配置。

| 输入 | 调用方式 | 返回 |
| --- | --- | --- |
| 任务 YAML、checkpoint、单张图片 | 由 `runtime.inferencer.type` 选取实现，调用 `predict_image(path)` | 检测返回逐图记录列表，`dt_bboxes` 每行为 `[x1, y1, x2, y2, score, class_id]`。分类返回模型输出字典，原生分类读取 `preds`，YOLO26 读取 `official_predictions`。CLI 的 `predict()` 另外负责渲染。[原生接口](../up/apis/inference.py) |
| 带 `up.json` 的 TorchScript 包、单张图片 | `Predictor(package, device).predict(path, confidence=...)` | 返回可序列化的字典。检测用 `detections`，分类用 `top5`。类别名称、预处理尺寸从模型包读取。置信度阈值只用于检测。[发布包接口](../tools/predict_image.py) |

在仓库根目录运行，`PACKAGE` 指向发布包，`IMAGE` 指向输入图片。

```bash
python tools/predict_image.py "$PACKAGE" "$IMAGE" --device cpu
```

同一进程服务多张图片时，用 `python tools/predict_image.py "$PACKAGE" --device cpu --stdio`。每行传入一个 JSON 对象，例如 `{"id":"sample","image":"sample.jpg"}`。成功响应包含 `id` 和 `result`，输入错误返回 `id` 和 `error`。检测框使用原图像素坐标 `xyxy`。YOLO 检测包用从零开始的 COCO80 索引，DETR 用 COCO 原始类别 ID，并返回 `class_id_space="coco_category_id"`。

## 训练内验证

`BaseRunner.predict_batches(consume)` 在各进程遍历本地验证数据，每个批次调用一次 `consume(output)`。它使用当前验证权重（含已启用的 EMA），关闭梯度，退出时恢复各子模块原有的训练状态。回调可以读取或保存输出。跨进程汇总由调用者负责。

`evaluate()` 复用这条前向路径。ResNet50、YOLOX-S 等常规数据集经 `dataset.dump(output)` 产生记录，再由 `dataset.evaluate(res_file, res)` 调用注册的评测器。DETR 和 YOLO26 的官方验证器需要逐批更新状态，其数据适配器实现以下接口。

| 调用 | 职责 |
| --- | --- |
| `begin_evaluation(model, device, amp, output_dir)` | 初始化本轮验证器。YOLO26 选择验证 dtype，DETR 绑定本次验证模型的 criterion。 |
| `update_metrics(output)` | DETR 使用目标标注计算验证损失并将预测按 `image_id` 交给 COCO 评测器。YOLO26 更新官方验证损失与检测或分类统计。 |
| `finish_evaluation()` | 各 rank 参加集合通信，汇总本地统计。 |
| `restore_evaluation_dtype()` | 修改过模型精度的适配器在此恢复 dtype。该清理也在批次失败时执行。 |
| `evaluate(res_file, results=None)` | 主进程产生 `Metric`。DETR 的比较键是 `bbox.AP`，YOLO26 使用官方 `fitness`。[DETR 实现](../up/tasks/det/plugins/detr/data/data_builder.py) · [YOLO26 实现](../up/tasks/det/plugins/yolo26/data/data_builder.py) |

## 独立验证 checkpoint

在与训练相同的平台环境中，选择任务与权重。脚本使用该任务的验证配方和四卡设置，运行目录中的 `eval.log` 记录汇总指标。

```bash
bash scripts/main_experiment.sh evaluate "$TASK" "$CHECKPOINT"
```

YOLO26 检测在 NVIDIA 上还会用验证仓的 `score_coco.py` 对保存的 `predictions.json` 计算 COCO AP。[主实验配方与指标](platform/MAIN_EXPERIMENTS.md)
