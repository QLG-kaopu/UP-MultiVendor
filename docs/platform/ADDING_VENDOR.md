# 新平台接入指南

`RuntimeBackend` 负责设备、混合精度和通信，`NativeOps` 负责模型用到的专用算子。模型和训练配置沿用 UP。

## 1. 注册平台

在目标机器上安装匹配的驱动、SDK、厂商 PyTorch 和 TorchVision，激活环境。在仓库中创建插件包 `plugins/example/`，在 `__init__.py` 注册设备和算子。

```python
from up.platform.native import register_native_ops
from up.runtime import register_backend
from .native_ops import NativeOps

register_backend("example", device_type="example_device",
                 dist_backend="example_collective", extension="torch_example")
register_native_ops("example", NativeOps)
```

把 `example` 换成平台注册名，其余三项分别填 `torch` 设备名、`torch.distributed` 通信后端名和厂商设备模块名。厂商 Torch 已内建设备时可省略 `extension`。设备 API 有差异时，在插件的 `runtime.py` 继承 [RuntimeBackend](../../up/runtime/backend.py)，通过 `backend_class=Backend` 注册，按需覆盖选卡、同步、显存、随机状态、AMP、DNN 策略或 SyncBN。

```bash
# 在仓库根目录执行
export PLATFORM=example PLUGINPATH="$PWD/plugins/example" TASK=yolox-s
bash scripts/main_experiment.sh install "$TASK"
```

## 2. 实现原生专用算子

卷积、矩阵乘等标准操作使用厂商 Torch。以下以 YOLOX-S 的匹配和检测后处理为例。

1. **查接口。** 在插件的 `native_ops.py` 继承 [NativeOps](../../up/platform/native.py)。按目标算子的签名核对形状、dtype、空输入和梯度，找到对应的 [NVIDIA 绑定](../../up/platform/nvidia/native_ops.py)。
2. **移植内核。** 参考 NVIDIA 的 [C++/CUDA 源码](../../up/extensions/csrc/)，用厂商编译器移植设备内核，或绑定等价的厂商优化算子。在插件内构建、安装扩展，由同名 `NativeOps` 方法调用。可微算子按原接口接入反向。共享 Torch 实现可作数值和性能对照。
3. **接入模型调用。** YOLOX-S 匹配用的 `overlap`，从 [Python 包装](../../up/extensions/python/iou_overlap.py) 可追到 [C++ 入口和 CUDA 内核](../../up/extensions/csrc/iou_overlap/)。该算子按 `+1` 闭区间计算。检测后处理另用连续坐标 NMS，需在 [ops.py](../../up/platform/ops.py) 将对应平台分派到新内核，返回原设备上的 `int64` 框索引。

## 3. 验收

先确认 UP 能选中新设备并完成反向。

```bash
python - <<'PY'
import os
import torch
from up.runtime import setup_runtime

rt = setup_runtime({"runtime": {"platform": os.environ["PLATFORM"]}})
rt.set_device(0)
x = torch.ones(2, device=rt.device, requires_grad=True)
x.square().sum().backward()
rt.module.synchronize()
torch.testing.assert_close(x.grad.cpu(), torch.full((2,), 2.0))
print(rt.platform, rt.device, rt.dist_backend)
PY
```

| 验收项 | 在新平台上检查什么 |
| --- | --- |
| 算子正确性 | 与 NVIDIA 使用相同输入和上游梯度，按原容差比对前向与反向。核对索引、空输入和任务使用的精度。 |
| 算子性能 | 用 profiler 确认训练和推理实际调用厂商内核。选模型常用形状，同卡、同精度预热后重复计时，与参考实现比较前向和反向耗时。 |
| 整网训练与推理 | 单卡检查参数更新、保存恢复、验证与推理。多卡检查集合通信，以及配方用到的 SyncBN、AMP 溢出跳步和恢复。 |

用同一任务配方测最终精度和训练效率。非 CUDA 兼容平台需先在 `EpochKernelTimer` 接入厂商的设备同步、profiler 活动和内核事件解析。数据、配置和结果字段见[主实验复现指南](MAIN_EXPERIMENTS.md)。

```bash
bash scripts/main_experiment.sh prepare "$TASK"
bash scripts/main_experiment.sh run "$TASK" accuracy
bash scripts/main_experiment.sh run "$TASK" efficiency
```
