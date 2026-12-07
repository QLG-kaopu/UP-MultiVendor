"""Shared detection helpers; complete native operators live behind NativeOps."""

from up.runtime import get_runtime

from . import torch_native


def box_overlap(b1, b2, mode="IoU"):
    """兼容入口按闭区间坐标计算重叠。"""
    ops = get_runtime().native_ops
    return getattr(ops, "box_overlap", torch_native.overlap)(b1, b2, mode)


def sigmoid_focal_loss(
    preds, targets, weight_pos, gamma, alpha, num_classes, reduction
):
    ops = get_runtime().native_ops
    loss = getattr(ops, "sigmoid_focal_loss", torch_native.sigmoid_focal)
    return loss(preds, targets, weight_pos, gamma, alpha, num_classes, reduction)


def nms(boxes, scores, threshold):
    """对连续 xyxy 坐标执行 NMS，返回输入设备上的 int64 原框索引。"""
    ops = get_runtime().native_ops
    platform_nms = getattr(ops, "nms", torch_native.continuous_nms)
    return platform_nms(boxes, scores, threshold)
