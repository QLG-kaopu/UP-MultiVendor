"""Exercise the public worker as a client with no UP checkout or training files."""

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from tools.predict_image import Predictor


class Detector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "rows",
            torch.tensor([[[0, 0, 8, 8, 0.75, 1], [0, 0, 8, 8, 0.5, 1]]]),
        )

    def forward(self, image):
        return self.rows


class Queries(torch.nn.Module):
    def forward(self, image, sizes):
        h, w = sizes[0].unbind()
        return (
            torch.stack((w * 0, h * 0, w, h)).reshape(1, 4),
            image.new_ones(1),
            sizes.new_full((1,), 13),
        )


class Classifier(torch.nn.Module):
    def forward(self, image):
        return image.mean(dim=(2, 3)).softmax(dim=1)


class Standalone(unittest.TestCase):
    def test_five_workers_preserve_request_and_prediction_contracts(self):
        names = list("rgb")
        norm = dict(mean=[0.5] * 3, std=[0.5] * 3)
        cases = [
            ("up-resnet50-fair-v1", Classifier(), dict(resize=16, **norm)),
            ("up-yolo26s-classify-v1", Classifier(), {}),
            ("up-yolo26s-detect-v1", Detector(), dict(stride=8)),
            ("up-yolox-s-v1", Detector(), dict(iou=0.65, max_det=300)),
            ("up-detr-r50-v1", Queries(), dict(max_size=32, **norm)),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cli = shutil.copy(
                Path(__file__).resolve().parents[1] / "tools/predict_image.py", folder
            )
            Image.new("RGB", (32, 16), "red").save(folder / "sample.png")
            for fmt, network, options in cases:
                with self.subTest(format=fmt):
                    labels = (
                        list(map(str, range(91)))
                        if isinstance(network, Queries)
                        else names
                    )
                    meta = dict(format=fmt, imgsz=16, names=labels, **options)
                    torch.jit.save(
                        torch.jit.script(network),
                        str(folder / "model.ts"),
                        _extra_files={"up.json": json.dumps(meta)},
                    )
                    requests = [{"id": "bad"}, {"id": "ok", "image": "sample.png"}]
                    client = subprocess.run(
                        [sys.executable, "-I", cli, "model.ts", "--stdio"],
                        cwd=folder,
                        input="\n".join(map(json.dumps, requests)),
                        text=True,
                        capture_output=True,
                        timeout=90,
                        check=True,
                    )
                    bad, good = map(json.loads, client.stdout.splitlines())
                    self.assertEqual(bad["id"], "bad")
                    self.assertIn("error", bad)
                    self.assertEqual(good["id"], "ok")
                    result = good["result"]
                    self.assertEqual(
                        (result["image"], result["width"], result["height"]),
                        ("sample.png", 32, 16),
                    )
                    if isinstance(network, Classifier):
                        self.assertEqual(result["top5"][0]["label"], "r")
                    elif isinstance(network, Queries):
                        self.assertEqual(result["class_id_space"], "coco_category_id")
                        self.assertEqual(result["detections"][0]["class_id"], 13)
                        self.assertEqual(
                            result["detections"][0]["xyxy"], [0, 0, 32, 16]
                        )
                    else:
                        rows = result["detections"]
                        self.assertEqual(len(rows), 1 if fmt == "up-yolox-s-v1" else 2)
                        self.assertEqual(rows[0]["xyxy"], [0, 0, 16, 16])

    def test_plain_torchscript_is_not_a_release_package(self):
        with tempfile.TemporaryDirectory() as tmp:
            package = Path(tmp) / "plain.ts"
            torch.jit.save(torch.jit.script(Classifier()), str(package))
            with self.assertRaisesRegex(ValueError, "up.json"):
                Predictor(package)
