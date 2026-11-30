import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

from tools.predict_image import detr_input, yolox_input, yolox_rows
from up.tasks.det.models.utils.anchor_generator import PointAnchorGenerator


class DetectorPackages(unittest.TestCase):
    def test_yolox_bgr_padding_and_raw_pixel_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "red.png"
            Image.new("RGB", (4, 2), "red").save(path)
            pixels, scale, size = yolox_input(path, 8)
        self.assertEqual((scale, size), (2, (4, 2)))
        self.assertEqual(pixels[:, 0, 0].tolist(), [0, 0, 255])
        self.assertEqual(pixels[:, -1, 0].tolist(), [114, 114, 114])

    def test_yolox_nms_preserves_other_classes_and_empty_result(self):
        rows = torch.tensor(
            [[0, 0, 2, 4, 0.9, 0], [0, 0, 2, 4, 0.8, 0], [0, 0, 2, 4, 0.5, 1]]
        )
        meta = dict(iou=0.65, max_det=300, names=["a", "b"])
        kept = yolox_rows(rows, 2, meta, 0.5)
        self.assertEqual([r["label"] for r in kept], ["a", "b"])
        self.assertEqual(kept[-1]["xyxy"], [0, 0, 1, 2])
        self.assertEqual(yolox_rows(rows, 2, meta, 1), [])

    def test_anchor_centers_and_detr_resize(self):
        for center, start in ((True, 4), (False, 0)):
            gen = PointAnchorGenerator(center=center)
            xy = gen.compute_locations_per_lever(1, 2, torch.tensor(8), "cpu")
            self.assertEqual(xy.tolist(), [[start, start], [8 + start, start]])
        meta = dict(imgsz=8, max_size=13, mean=[0, 0, 0], std=[1, 1, 1])
        for source, expected in [((9, 2), (3, 13)), ((4, 6), (12, 8))]:
            self.assertEqual(
                tuple(detr_input(Image.new("RGB", source), meta).shape[1:]), expected
            )
