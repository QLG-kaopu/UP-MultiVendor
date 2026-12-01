"""Export the verified FAIR ResNet50 and check eager parity before publishing."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import torch
from easydict import EasyDict
from PIL import Image

if __package__:
    from .archive_digest import authenticate
    from .predict_image import Predictor
else:
    from archive_digest import authenticate
    from predict_image import Predictor


class Scores(torch.nn.Module):
    def __init__(self, network):
        super().__init__()
        self.network = network

    def forward(self, image):
        return self.network({"image": image})["scores"]


def fair_metadata(cfg):
    data = cfg["dataset"]["test"]["dataset"]["kwargs"]
    resize, crop, tensor, norm = data["transformer"]
    if (
        cfg["num_classes"] != 1000
        or [x["type"] for x in cfg["net"]]
        != ["resnet50", "base_cls_head", "base_cls_postprocess"]
        or data["image_reader"]["type"] != "fs_pillow"
        or data["image_reader"]["kwargs"]["color_mode"] != "RGB"
        or resize
        != {"type": "torch_resize", "kwargs": {"size": 256, "interpolation": "bicubic"}}
        or crop != {"type": "torch_center_crop", "kwargs": {"size": 224}}
        or tensor != {"type": "to_tensor"}
        or norm
        != {
            "type": "normalize",
            "kwargs": {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]},
        }
    ):
        raise ValueError(
            "Expected the archived FAIR ResNet50 single-crop validation recipe"
        )
    return dict(
        format="up-resnet50-fair-v1",
        imgsz=crop["kwargs"]["size"],
        resize=resize["kwargs"]["size"],
        mean=norm["kwargs"]["mean"],
        std=norm["kwargs"]["std"],
        names=list(map(str, range(1000))),
    )


@torch.inference_mode()
def build(archive, image, output):
    from up.data.datasets.transforms import build_transformer
    from up.models.model_helper import ModelHelper

    manifest = json.loads((archive / "result.json").read_text(encoding="utf-8"))
    result = manifest["result"]
    if manifest["task"] != "resnet50" or result["status"] != "verified":
        raise ValueError("Expected a verified ResNet50 result manifest")
    with (archive / "config" / Path(result["evaluation_config"]).name).open(
        "rb"
    ) as stream:
        authenticate(stream, result["evaluation_config_sha256"])
        cfg = json.load(stream)
    meta = fair_metadata(cfg)
    with (archive / "checkpoints" / Path(result["checkpoint"]).name).open(
        "rb"
    ) as stream:
        authenticate(stream, result["checkpoint_sha256"])
        payload = torch.load(stream, map_location="cpu", weights_only=False)
    model = ModelHelper(cfg["net"]).eval()
    if payload.get("ema"):
        raise ValueError("Expected non-EMA FAIR checkpoint")
    model.load_state_dict(payload["model"], strict=True)
    meta.update(checkpoint_sha256=result["checkpoint_sha256"], weights="model")
    network = Scores(model).eval()
    transform = build_transformer(
        cfg["dataset"]["test"]["dataset"]["kwargs"]["transformer"]
    )
    with Image.open(image) as source:
        rgb = source.convert("RGB")
    reference = transform(EasyDict(image=rgb)).image.unsqueeze(0)
    expected = network(reference)
    graph = torch.jit.trace(network, reference)
    # Reopen the serialized graph and exercise the independent application transform.
    with tempfile.TemporaryDirectory(dir=output.parent) as folder:
        path = Path(folder) / "candidate.ts"
        with path.open("xb") as stream:
            torch.jit.save(graph, stream, _extra_files={"up.json": json.dumps(meta)})
        app = Predictor(path)
        actual_input = app.transform(rgb).unsqueeze(0)
        torch.testing.assert_close(actual_input, reference, atol=0, rtol=0)
        actual = app.model(actual_input)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        predictions = app.predict(image)["top5"]
        values, indices = expected[0].topk(5)
        if [(p["class_id"], p["score"]) for p in predictions] != list(
            zip(indices.tolist(), values.tolist())
        ):
            raise ValueError("Application top-5 differs from eager reference")
        with output.open("xb") as dest, path.open("rb") as src:
            shutil.copyfileobj(src, dest)
    print(
        json.dumps(
            dict(
                format=meta["format"],
                checkpoint_sha256=meta["checkpoint_sha256"],
                scores=actual.numel(),
                max_abs_diff=(actual - expected).abs().max().item(),
                top5=predictions,
            )
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Trusted verified result directory")
    parser.add_argument("image", type=Path, help="Parity image")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.archive, args.image, args.output)


if __name__ == "__main__":
    main()
