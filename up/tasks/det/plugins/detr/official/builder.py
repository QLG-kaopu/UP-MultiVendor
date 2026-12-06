"""Build the box-detection model from the modules vendored in this plugin."""

from torchvision.models import ResNet50_Weights, resnet50

from up.utils.env.dist_helper import env

from .backbone import BackboneBase, FrozenBatchNorm2d, Joiner
from .detr import DETR, PostProcess, SetCriterion
from .matcher import HungarianMatcher
from .position_encoding import PositionEmbeddingSine
from .transformer import Transformer


def build_model(args, *, checkpoint_classes=None):
    """Construct the pinned COCO DETR recipe without loading a source checkout."""
    if args.masks:
        raise NotImplementedError("This plugin currently supports box detection")
    if args.backbone != "resnet50":
        raise ValueError("This recipe supports the ResNet-50 backbone")

    training_recipe = checkpoint_classes is None
    num_classes = (
        (91 if args.dataset_file == "coco" else 20)
        if training_recipe
        else checkpoint_classes
    )
    if args.position_embedding not in ("sine", "v2"):
        raise ValueError("This recipe supports sine position embeddings")
    weights = (
        ResNet50_Weights.IMAGENET1K_V1 if training_recipe and env.is_master() else None
    )
    body = resnet50(
        weights=weights,
        norm_layer=FrozenBatchNorm2d,
        replace_stride_with_dilation=[False, False, args.dilation],
    )
    backbone = BackboneBase(
        body,
        train_backbone=training_recipe and args.lr_backbone > 0,
        num_channels=2048,
        return_interm_layers=False,
    )
    joined_backbone = Joiner(
        backbone, PositionEmbeddingSine(args.hidden_dim // 2, normalize=True)
    )
    joined_backbone.num_channels = 2048
    detector = DETR(
        joined_backbone,
        Transformer(
            d_model=args.hidden_dim,
            dropout=args.dropout,
            nhead=args.nheads,
            dim_feedforward=args.dim_feedforward,
            num_encoder_layers=args.enc_layers,
            num_decoder_layers=args.dec_layers,
            normalize_before=args.pre_norm,
            return_intermediate_dec=True,
        ),
        num_classes=num_classes,
        num_queries=args.num_queries,
        aux_loss=args.aux_loss,
    )

    postprocessors = {"bbox": PostProcess()}
    if not training_recipe:
        criterion = SetCriterion(num_classes, None, {}, args.eos_coef, [])
        return detector, criterion, postprocessors

    weight_dict = {
        "loss_ce": 1,
        "loss_bbox": args.bbox_loss_coef,
        "loss_giou": args.giou_loss_coef,
    }
    if args.aux_loss:
        auxiliary = {
            f"{key}_{layer}": value
            for layer in range(args.dec_layers - 1)
            for key, value in weight_dict.items()
        }
        weight_dict.update(auxiliary)

    matcher = HungarianMatcher(
        cost_class=args.set_cost_class,
        cost_bbox=args.set_cost_bbox,
        cost_giou=args.set_cost_giou,
    )
    criterion = SetCriterion(
        num_classes,
        matcher=matcher,
        weight_dict=weight_dict,
        eos_coef=args.eos_coef,
        losses=["labels", "boxes", "cardinality"],
    )
    return detector, criterion, postprocessors
