"""Publish a trusted archived YOLOX-S or DETR-R50 checkpoint after CPU parity checks."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from easydict import EasyDict
from PIL import Image

if __package__:
    from .archive_digest import authenticate
    from .predict_image import Predictor, detr_input, yolox_input
    from .release_devices import bind_detector_devices
else:
    from archive_digest import authenticate
    from predict_image import Predictor, detr_input, yolox_input
    from release_devices import bind_detector_devices


class Candidates(torch.nn.Module):
    """Keep the traced graph independent of the image-dependent NMS keep list."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, image):
        return self.model({"image": image})["candidates"]


class Unfiltered:
    def __init__(self, predictor):
        self.predictor = predictor

    def predict(self, preds):
        return {"candidates": self.predictor.candidates(preds)}


class DetrBoxes(torch.nn.Module):
    def __init__(self, module):
        super().__init__()
        self.detector = module.detector
        self.post = module.postprocessors["bbox"]

    def forward(self, image, sizes):
        from util.misc import NestedTensor

        mask = torch.zeros_like(image[:, 0], dtype=torch.bool)
        row = self.post(self.detector(NestedTensor(image, mask)), sizes)[0]
        return row["boxes"], row["scores"], row["labels"]


def load_inputs(archive):
    receipt = json.loads((archive / "result.json").read_text(encoding="utf-8"))
    if receipt["result"]["status"] != "verified":
        raise ValueError("Expected a verified result manifest")
    task = receipt["task"]
    if task not in {"yolox-s", "detr-r50"}:
        raise ValueError(f"Unexpected detector: {task}")
    files = {row["role"]: row for row in receipt["files"]}
    config = files["evaluation_config"]
    with (archive / "config" / Path(config["path"]).name).open("rb") as stream:
        authenticate(stream, config["sha256"])
        cfg = yaml.safe_load(stream)
    weights = files["checkpoint"]
    if weights["sha256"] != receipt["result"]["checkpoint_sha256"]:
        raise ValueError("Checkpoint digest disagrees with result")
    with (archive / "checkpoints" / Path(weights["path"]).name).open("rb") as stream:
        authenticate(stream, weights["sha256"])
        checkpoint = torch.load(stream, weights_only=False, map_location="cpu")
    state = (
        checkpoint["ema"]["ema_state_dict"]
        if task == "yolox-s"
        else checkpoint["model"]
    )
    return task, cfg, state, weights["sha256"]


def yolox_reference(model, cfg, image):
    from up.data.datasets.transforms import build_transformer

    data = cfg["dataset"]["test"]["dataset"]["kwargs"]
    transform = data["transformer"]
    resize = transform[0]["kwargs"]
    if data["image_reader"]["kwargs"]["color_mode"] != "BGR" or transform != [
        {
            "type": "keep_ar_resize_max",
            "kwargs": {"max_size": 640, "padding_type": "left_top", "padding_val": 114},
        },
        {"type": "custom_to_tensor"},
    ]:
        raise ValueError("Unsupported YOLOX validation transform")
    post = model.yolox_post
    predictor = post.predictor
    meta = dict(
        format="up-yolox-s-v1",
        imgsz=resize["max_size"],
        iou=predictor.nms_cfg["nms_iou_thresh"],
        max_det=predictor.top_n,
        names=list(map(str, range(predictor.num_classes))),
    )
    pixels = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
    ref = build_transformer(transform)(EasyDict(image=pixels))
    actual, _, _ = yolox_input(image, meta["imgsz"])
    torch.testing.assert_close(actual, ref.image, rtol=0, atol=0)
    args = (ref.image.unsqueeze(0),)
    expected = model({"image": args[0]})["dt_bboxes"][:, 1:].clone()
    expected = expected[expected[:, 5] > 0]  # Legacy predictor uses a zero sentinel.
    expected[:, :4] /= ref.scale_factor[0]
    expected[:, 5] -= 1
    post.predictor = Unfiltered(predictor)
    return Candidates(model), args, meta, expected, predictor.pre_nms_score_thresh


def detr_reference(model, image):
    from datasets.coco import make_coco_transforms
    from util.misc import nested_tensor_from_tensor_list

    meta = dict(
        format="up-detr-r50-v1",
        imgsz=800,
        max_size=1333,
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
        names=list(map(str, range(91))),
    )
    with Image.open(image) as source:
        rgb = source.convert("RGB")
    tensor, _ = make_coco_transforms("val")(rgb, None)
    torch.testing.assert_close(detr_input(rgb, meta), tensor, rtol=0, atol=0)
    sizes = torch.tensor([[rgb.height, rgb.width]])
    result = model(
        {
            "samples": nested_tensor_from_tensor_list([tensor]),
            "targets": [{"orig_size": sizes[0]}],
        }
    )["official_predictions"][0]
    expected = torch.cat(
        (result["boxes"], result["scores"][:, None], result["labels"][:, None]), dim=1
    )
    return DetrBoxes(model.official), (tensor.unsqueeze(0), sizes), meta, expected, 0.0


@torch.inference_mode()
def build(archive, image, output, source):
    from up.models.model_helper import ModelHelper

    task, cfg, state, digest = load_inputs(archive)
    if task == "detr-r50":
        if source is None:
            raise ValueError(
                "DETR packaging requires --source pointing to the pinned official checkout"
            )
        cfg["net"][0]["kwargs"]["source"] = str(source)
    model = ModelHelper(cfg["net"]).eval()
    model.load_state_dict(state, strict=True)
    graph, args, meta, expected, threshold = (
        yolox_reference(model, cfg, image)
        if task == "yolox-s"
        else detr_reference(model, image)
    )
    meta.update(
        checkpoint_sha256=digest, weights="ema" if task == "yolox-s" else "model"
    )
    traced = torch.jit.trace(graph.eval(), args)
    bind_detector_devices(traced)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "candidate.ts"
        with path.open("xb") as stream:
            torch.jit.save(traced, stream, _extra_files={"up.json": json.dumps(meta)})
        app = Predictor(path)

        def check(sample, reference, cutoff):
            rows = app.predict(sample, confidence=cutoff)["detections"]
            actual = torch.tensor(
                [r["xyxy"] + [r["score"], r["class_id"]] for r in rows]
            ).reshape(-1, 6)
            torch.testing.assert_close(actual[:, 5], reference[:, 5], rtol=0, atol=0)
            torch.testing.assert_close(
                actual[:, :5], reference[:, :5], rtol=1e-5, atol=1e-4
            )
            return dict(
                rows=len(rows),
                max_abs_diff=(actual - reference).abs().max().item() if rows else 0,
            )

        checks = [check(image, expected, threshold)]
        if task == "detr-r50":
            # Traced attention must handle more than the original token grid.
            other = Path(tmp) / "portrait.png"
            with Image.open(image) as im:
                im.transpose(Image.Transpose.ROTATE_90).resize((291, 617)).save(other)
            _, _, _, reference, cutoff = detr_reference(model, other)
            checks.append(check(other, reference, cutoff))
        with output.open("xb") as dest, path.open("rb") as src:
            shutil.copyfileobj(src, dest)
    print(json.dumps(dict(task=task, checkpoint_sha256=digest, checks=checks)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source", type=Path, help="DETR source with the archived package digest"
    )
    args = parser.parse_args()
    build(args.archive, args.image, args.output, args.source)
