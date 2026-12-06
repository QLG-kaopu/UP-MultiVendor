"""Official COCO model/criterion plugged into the existing UP BaseRunner."""

from argparse import Namespace

import torch
from torch import nn

from up.utils.general.registry_factory import MODULE_ZOO_REGISTRY

from ..official.builder import build_model
from ..official.misc import NestedTensor


@MODULE_ZOO_REGISTRY.register("official_detr")
class OfficialDetr(nn.Module):
    """DETR with the original COCO category IDs and auxiliary decoder losses."""

    def __init__(
        self, source=None, package_sha256=None, model_args=None, checkpoint_classes=None
    ):
        # Accept the source keys in older YAMLs and checkpoints.
        super().__init__()
        args = Namespace(**model_args)
        self.detector, self.criterion, self.postprocessors = build_model(
            args, checkpoint_classes=checkpoint_classes
        )
        self.deploy = False

    def forward(self, batch):
        if self.deploy:
            image = batch["image"]
            samples = NestedTensor(
                image,
                torch.zeros(
                    (image.shape[0], image.shape[2], image.shape[3]),
                    dtype=torch.bool,
                    device=image.device,
                ),
            )
        else:
            samples = batch["samples"]
        predictions = self.detector(samples)
        if self.deploy:
            return {
                "blobs_logits": predictions["pred_logits"],
                "blobs_boxes": predictions["pred_boxes"],
            }
        if self.training:
            components = self.criterion(predictions, batch["targets"])
            weights = self.criterion.weight_dict
            total = sum(
                components[key] * weights[key] for key in components if key in weights
            )
            return {
                "model.loss": total,
                "metrics": {key: value.detach() for key, value in components.items()},
            }
        sizes = torch.stack([target["orig_size"] for target in batch["targets"]])
        return {
            "official_predictions": self.postprocessors["bbox"](predictions, sizes),
            "detr_outputs": predictions,
        }
