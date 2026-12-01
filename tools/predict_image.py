"""Predict images with a trusted UP package, without UP or training data."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def letterbox(pixels, size, stride):
    h, w = pixels.shape[:2]
    gain = size / max(h, w)
    rh, rw = max(1, round(h * gain)), max(1, round(w * gain))
    dh, dw = ((size - rh) % stride) / 2, ((size - rw) % stride) / 2
    resized = cv2.resize(pixels, (rw, rh), interpolation=cv2.INTER_LINEAR)
    padded = cv2.copyMakeBorder(
        resized,
        round(dh - 0.1),
        round(dh + 0.1),
        round(dw - 0.1),
        round(dw + 0.1),
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return torch.from_numpy(padded).permute(2, 0, 1)


def detection_rows(rows, padded_shape, size, names, confidence):
    rows = rows[rows[:, 4] > confidence]
    w, h = size
    ph, pw = padded_shape
    gain = min(ph / h, pw / w)
    for axis, limit, pad in [
        (0, w, round((pw - w * gain) / 2 - 0.1)),
        (1, h, round((ph - h * gain) / 2 - 0.1)),
    ]:
        rows[:, axis:4:2] = ((rows[:, axis:4:2] - pad) / gain).clamp(0, limit)
    return json_rows(rows, names)


def json_rows(rows, names):
    return [
        {
            "xyxy": row[:4],
            "score": row[4],
            "class_id": int(row[5]),
            "label": names[int(row[5])],
        }
        for row in rows.tolist()
    ]


def yolox_input(path, size):
    # Match the validation reader, including OpenCV JPEG decoding and BGR order.
    pixels = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if pixels is None:
        raise ValueError("Could not decode image")
    h, w = pixels.shape[:2]
    scale = size / max(h, w)
    if min(h, w) * scale <= 0.5:
        raise ValueError("Image too narrow for YOLOX resize")
    resized = cv2.resize(
        pixels, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR
    )
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return torch.from_numpy(canvas).permute(2, 0, 1).float(), scale, (w, h)


def yolox_rows(rows, scale, meta, confidence):
    from torchvision.ops import nms

    rows = rows[rows[:, 4] >= confidence]
    boxes = rows[:, :4] + rows[:, 5:6] * 4096
    keep = nms(boxes, rows[:, 4], meta["iou"])[: meta["max_det"]]
    rows = rows[keep]
    rows[:, :4] /= scale
    return json_rows(rows, meta["names"])


def detr_input(rgb, meta):
    from torchvision.transforms import functional as F

    w, h = rgb.size
    short, long = sorted((w, h))
    size = meta["imgsz"]
    if long * size > short * meta["max_size"]:
        size = round(meta["max_size"] * short / long)
    if size < 1:
        raise ValueError("Image too narrow for DETR resize")
    shape = (int(size * h / w), size) if w < h else (size, int(size * w / h))
    return F.normalize(F.to_tensor(F.resize(rgb, shape)), meta["mean"], meta["std"])


def read_rgb(path):
    with Image.open(path) as source:
        return source.convert("RGB")


class Predictor:
    """Load once per worker. Each call returns one JSON-compatible prediction."""

    def __init__(self, package, device="cpu"):
        extra = {"up.json": ""}
        with Path(package).open("rb") as stream:
            self.model = torch.jit.load(
                stream, map_location=device, _extra_files=extra
            ).eval()
        if not extra["up.json"]:
            raise ValueError("Expected a UP model package with embedded up.json")
        self.meta = json.loads(extra["up.json"])
        self.device = device
        fmt = self.meta.get("format")
        if fmt in {"up-yolo26s-classify-v1", "up-resnet50-fair-v1"}:
            from torchvision import transforms as T

            size = self.meta["imgsz"]
            if fmt == "up-resnet50-fair-v1":
                self.transform = T.Compose(
                    [
                        T.Resize(
                            self.meta["resize"],
                            interpolation=T.InterpolationMode.BICUBIC,
                        ),
                        T.CenterCrop(size),
                        T.ToTensor(),
                        T.Normalize(self.meta["mean"], self.meta["std"]),
                    ]
                )
            else:
                self.transform = T.Compose(
                    [T.Resize(size), T.CenterCrop(size), T.ToTensor()]
                )
            self.detect = False
            self._run = self._classify
        else:
            detectors = {
                "up-yolo26s-detect-v1": self._yolo26,
                "up-yolox-s-v1": self._yolox,
                "up-detr-r50-v1": self._detr,
            }
            if fmt not in detectors:
                raise ValueError(f"Unsupported model package format: {fmt}")
            self.detect = True
            self._run = detectors[fmt]

    @torch.inference_mode()
    def predict(self, image, *, confidence=None):
        path = Path(image)
        if self.detect:
            confidence = 0.25 if confidence is None else confidence
            if not 0 <= confidence <= 1:
                raise ValueError("confidence must be in [0, 1]")
        elif confidence is not None:
            raise ValueError("confidence is a detection option")
        (width, height), prediction = self._run(path, confidence)
        return dict(image=path.name, width=width, height=height, **prediction)

    def _classify(self, path, _confidence):
        rgb = read_rgb(path)
        scores = self.model(self.transform(rgb).unsqueeze(0).to(self.device))[0].cpu()
        names = self.meta["names"]
        values, indices = scores.topk(min(5, len(names)))
        return rgb.size, {
            "top5": [
                {"class_id": i, "label": names[i], "score": s}
                for i, s in zip(indices.tolist(), values.tolist())
            ]
        }

    def _yolo26(self, path, confidence):
        rgb = read_rgb(path)
        tensor = letterbox(np.asarray(rgb), self.meta["imgsz"], self.meta["stride"])
        batch = tensor.unsqueeze(0).to(self.device).float() / 255
        return rgb.size, {
            "detections": detection_rows(
                self.model(batch)[0].cpu(),
                tensor.shape[1:],
                rgb.size,
                self.meta["names"],
                confidence,
            )
        }

    def _yolox(self, path, confidence):
        tensor, scale, size = yolox_input(path, self.meta["imgsz"])
        rows = self.model(tensor.unsqueeze(0).to(self.device))[0]
        return size, {"detections": yolox_rows(rows, scale, self.meta, confidence)}

    def _detr(self, path, confidence):
        rgb = read_rgb(path)
        tensor = detr_input(rgb, self.meta).unsqueeze(0).to(self.device)
        sizes = torch.tensor([[rgb.height, rgb.width]], device=self.device)
        boxes, scores, ids = self.model(tensor, sizes)
        rows = torch.cat((boxes, scores[:, None], ids[:, None]), dim=1)
        return rgb.size, {
            "detections": json_rows(rows[scores >= confidence], self.meta["names"]),
            "class_id_space": "coco_category_id",
        }


def serve(predictor, requests, responses):
    """Local trusted-client protocol: one JSON request and response per line."""
    for line in requests:
        request_id = None
        try:
            request = json.loads(line)
            if not isinstance(request, dict):
                raise ValueError("Expected an object with an image path")
            request_id = request.get("id")
            if not isinstance(request.get("image"), str):
                raise ValueError("Expected an object with an image path")
            unknown = request.keys() - {"image", "id", "confidence"}
            if unknown:
                raise ValueError(f"Unknown request fields: {sorted(unknown)}")
            prediction = predictor.predict(
                request["image"], confidence=request.get("confidence")
            )
            response = {"id": request_id, "result": prediction}
        except (ValueError, OSError, TypeError) as error:
            response = {"id": request_id, "error": str(error)}
        print(json.dumps(response), file=responses, flush=True)


def main(detector_only=False):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("image", type=Path, nargs="?")
    p.add_argument(
        "--stdio",
        action="store_true",
        help="Serve trusted local JSON Lines requests on stdin",
    )
    p.add_argument("--device", default="cpu")
    p.add_argument("--confidence", type=float)
    a = p.parse_args()
    if a.stdio == (a.image is not None) or (a.stdio and a.confidence is not None):
        p.error(
            "Supply one image or --stdio; in --stdio mode confidence belongs to each request"
        )
    predictor = Predictor(a.package, a.device)
    if detector_only and not predictor.detect:
        p.error("Expected a detection package")
    if a.stdio:
        serve(predictor, sys.stdin, sys.stdout)
    else:
        print(json.dumps(predictor.predict(a.image, confidence=a.confidence)))


if __name__ == "__main__":
    main()
