# 昇腾 NPU 适配

昇腾 NPU 使用配套的 PyTorch、`torch_npu`、CANN 和 HCCL，设备名为 `npu`。[PR #8 的四卡验收记录](https://github.com/jingfengou/UP-MultiVendor/pull/8)覆盖 ResNet50、YOLOX-S、YOLO26s（分类和检测）和 DETR R50 的训练、推理与评分。该记录对应 PR 版本 `82be735`。

| 文件 | 接口 |
| --- | --- |
| [runtime.py](runtime.py) | 继承 `RuntimeBackend`，配置卷积和矩阵乘法精度，在确定性模式下关闭内部格式。默认使用 `torch.npu`，通信后端为 HCCL。 |
| [native_ops.py](native_ops.py) | `overlap`、`naive_nms`、`sigmoid_focal` 绑定共享 Torch 实现。全部算子的签名、输入输出和梯度要求见[公共接口](../native.py)。 |
| [nms.py](nms.py) | YOLOX 等检测模型的连续坐标 NMS。核对阈值边界、同分框、空输入和返回的本卡 int64 索引。 |

```yaml
runtime:
  platform: ascend_npu
```

`runtime.platform` 已接入公共训练、验证和推理入口。若 SDK 缺少已启用的算子，可在本目录绑定兼容接口或添加独立编译的源码，保留公共参数、输出与梯度契约。

[昇腾 910B 安装与运行指南](../../../docs/platform/ASCEND_910B.md) · [公共接口和验收命令](../../../docs/platform/ADDING_VENDOR.md) · [专用算子契约](../native.py) · [torch_npu](https://github.com/Ascend/pytorch)
