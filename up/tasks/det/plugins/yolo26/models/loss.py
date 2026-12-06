"""YOLO26 box loss with a portable task-aligned candidate counter."""

import torch


def select_topk_candidates(metrics, topk, eps, topk_mask=None):
    values, indices = torch.topk(metrics, topk, dim=-1, largest=True)
    if topk_mask is None:
        topk_mask = (values.max(-1, keepdim=True).values > eps).expand_as(indices)
    indices.masked_fill_(~topk_mask, 0)
    # Small integer sums are exact in FP32, including duplicate masked indices.
    counts = torch.zeros_like(metrics, dtype=torch.float32)
    counts.scatter_add_(-1, indices, torch.ones_like(indices, dtype=torch.float32))
    counts.masked_fill_(counts > 1, 0)
    return counts.to(metrics.dtype)


def build_detection_loss(network):
    from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
    from ultralytics.utils.tal import TaskAlignedAssigner

    class Assigner(TaskAlignedAssigner):
        def select_topk_candidates(self, metrics, topk_mask=None):
            return select_topk_candidates(metrics, self.topk, self.eps, topk_mask)

    class BoxLoss(v8DetectionLoss):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            reference = self.assigner
            self.assigner = Assigner(
                topk=reference.topk,
                topk2=reference.topk2,
                num_classes=reference.num_classes,
                alpha=reference.alpha,
                beta=reference.beta,
                stride=reference.stride,
                stride_ratio=reference.stride_ratio,
                eps=reference.eps,
            )

    return E2ELoss(network, loss_fn=BoxLoss)
