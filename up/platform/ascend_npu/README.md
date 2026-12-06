# 昇腾 NPU 适配

本目录实现昇腾 910B（`runtime.platform=ascend_npu`）的运行时后端与算子适配，使用 PyTorch、`torch_npu`、CANN 与 HCCL，设备类型为 `npu`。实机验收环境为 4 × Ascend 910B2C（64 GB HBM2e、CANN 8.5.0、Python 3.11、PyTorch 2.7.1 + `torch-npu 2.7.1.post2`）。

```yaml
runtime:
  platform: ascend_npu
```

## 目录内模块

| 文件 | 负责的接口与当前实现 |
| --- | --- |
| [runtime.py](runtime.py) | 继承 `RuntimeBackend`，默认绑定 `torch.npu` 与 HCCL。覆写 `configure_dnn()` 和 `dnn_state()`，处理 HF32 双开关、确定性模式与 CANN 8.5.0 奇数尺寸 FP32 卷积规避。 |
| [native_ops.py](native_ops.py) | 按 `NativeOps` 契约提供专用算子。主实验 5 个模型仅使用 `overlap` 与 `naive_nms`，均已复用并真机验收共享 Torch 实现（其余 13 项按需扩展，继续继承未实现报错）。 |
| [nms.py](nms.py) | YOLOX 检测后处理的连续坐标 NMS，复用共享 Torch 实现，已核对阈值边界、同分框、空输入及本卡 `int64` 索引输出。 |

## 各模块新增逻辑与作用

除 `up/platform/ascend_npu/` 外，由于昇腾 910B 是仓内首个真正走非 CUDA 设备路径（`device_type != "cuda"`）的平台（沐曦 C500 经 MACA 复用 `cuda` 路径），实跑暴露出公共层与外部模型插件中几处隐含 CUDA 假设。所有跨文件改动均保持设备无关或通过 `RuntimeBackend` 抽象隔离，不影响 NVIDIA 与沐曦 C500 的原有执行路径：

| 模块 | 新增逻辑 | 作用与原因 |
| --- | --- | --- |
| [up/platform/ascend_npu/runtime.py](runtime.py) | `Backend`、`configure_dnn()`、`dnn_state()`、`_install_odd_stride_fp32_conv2d_guard()` | 封装昇腾专属的 CANN / `torch_npu` 策略映射、审计字段输出与 CANN 8.5.0 算子异常规避。 |
| [up/runtime/backend.py](../../runtime/backend.py) | `_parse_dnn_options()`、`dnn_state()`（默认返回 `{}`） | 复用 DNN 参数校验逻辑，并为各厂商后端提供统一的审计扩展点，避免公共审计模块出现厂商分支判断。 |
| [up/utils/general/recipe_audit.py](../../utils/general/recipe_audit.py) | 在 `dnn` 审计字典中合入 `**runner.runtime.dnn_state()` | 记录后端实际生效的精度/策略开关（如昇腾的 HF32 与内部格式状态），CUDA 平台返回 `{}` 无变化。 |
| [up/tasks/det/plugins/detr/data/data_builder.py](../../tasks/det/plugins/detr/data/data_builder.py) | `_runtime_all_gather()`（基于 `dist.all_gather_object()`）并在 `finish_evaluation()` 中对非 CUDA 后端替换 `util.misc.all_gather` / `datasets.coco_eval.all_gather` | Facebook 官方 DETR 的 `util/misc.py:all_gather` 硬编码了 `.to("cuda")` 与 `device="cuda"`，多卡评估汇总会报 CUDA 不可用；替换后支持 HCCL 及所有非 CUDA 后端。 |
| [up/tasks/det/plugins/yolo26/models/model.py](../../tasks/det/plugins/yolo26/models/model.py) | `YOLO26ForUP.check_amp()` 增加 `device.type != "cuda"` 分支 | Ultralytics 官方 `check_amp()` 硬编码了 CUDA 检测，非 CUDA 设备直接报错；改为在当前设备做一次 FP32 与 `get_runtime().amp.autocast` 前向有限性校验，CUDA 仍走原逻辑。 |
| [up/tasks/det/plugins/yolo26/utils/seed_helper.py](../../tasks/det/plugins/yolo26/utils/seed_helper.py) | `initialize_seed()` 在 `runtime.device_type != "cuda"` 时补调 `runtime.module.manual_seed(_all)`，并在 `deterministic=True` 时调用 `runtime.configure_dnn({"deterministic": True})` | Ultralytics `init_seeds()` 仅设置 `torch.cuda` 随机种子且不触发非 CUDA 后端的确定性配置；补齐后适用于所有非 CUDA 平台。 |
| [scripts/main_experiment.sh](../../../scripts/main_experiment.sh) | `vendor-torch.txt` 增锁 `torch-npu` / `torch-mlu`；支持 `UP_VERIFY_ROOT` 覆盖验证仓路径 | 防止 `pip install` 升级或冲掉已安装的厂商 PyTorch 插件包；允许本地指向带 NPU 计时支持的 `up-model-verify`。 |
| [tests/test_adapter_configuration.py](../../../tests/test_adapter_configuration.py) | `test_ascend_configure_dnn_maps_hf32_and_deterministic`、`test_detr_finish_evaluation_replaces_all_gather_only_off_cuda` | 校验 `ascend_npu` 的 `allow_tf32` 双开关映射、`deterministic` 内部格式切换、禁用 CANN 报错契约与 `dnn_state()` 输出，以及 DETR 非 CUDA 分布式评估替换逻辑。 |

## CANN / torch_npu 关键适配说明

- **严格 FP32（HF32 双开关）**：`torch_npu` 默认关闭 `matmul.allow_hf32` 但开启 `conv.allow_hf32`。`configure_dnn({"allow_tf32": False})` 同时关闭两个开关，保证 ResNet50、DETR 等严格 FP32 配方按 IEEE FP32 计算（真机 Conv2d 相对误差 `4.05e-7`，8192³ SGEMM 相对误差 `1.12e-6`）。
- **确定性模式性能回退**：在 CANN 8.5.0 下开启 `torch.use_deterministic_algorithms(True)` 且保持 `allow_internal_format=True` 时，卷积与 BN 反向会落入旧版 ACLOP 路径并出现 >16× 退化与剧烈抖动。`configure_dnn({"deterministic": True})` 关闭 `torch.npu.config.allow_internal_format` 将反向切至 `aclnn` OPAPI 内核。
- **FP32 奇数尺寸 `1×1 stride>1` 卷积规避**：CANN 8.5.0 在严格 FP32 下，`Conv2DBackpropFilter_NC1HWC0_FRACTALZ_FP32` 对无 padding 的 `1×1, stride>1` 卷积在输入 H/W 不能被 stride 整除时会多读一行/列触发 MTE 越界（ACL `507015`）。`_install_odd_stride_fp32_conv2d_guard()` 仅在满足该窄条件时改写为 `input[:, :, ::sh, ::sw].contiguous()` 配合 `stride=(1, 1)`，前向与反向梯度在数学上完全等价。
- **HCCL 集合通信超时**：首次运行 `yolo26-cls` 在 rank 0 扫描 128 万张 ImageNet 图像生成缓存期间会超过 HCCL 默认 120 秒超时，已在容器启动命令中通过 `-e HCCL_EXEC_TIMEOUT=1800` 配置（环境类问题在容器与启动层解决）。

[昇腾 910B 安装与运行指南](../../../docs/platform/ASCEND_910B.md) · [公共接口和验收命令](../../../docs/platform/ADDING_VENDOR.md) · [专用算子契约](../native.py) · [torch_npu](https://github.com/Ascend/pytorch)
