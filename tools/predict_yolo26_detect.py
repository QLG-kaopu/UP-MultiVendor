"""Predict one RGB image with a trusted published UP YOLO26s detection package."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


def predict(package, image, device="cpu", confidence=0.25):
    if not 0 <= confidence <= 1:
        raise ValueError("confidence must be in [0, 1]")
    extra = {"up.json": ""}
    with package.open("rb") as stream:
        model = torch.jit.load(stream, map_location=device, _extra_files=extra).eval()
    meta = json.loads(extra["up.json"])
    if meta["format"] != "up-yolo26s-detect-v1":
        raise ValueError("Not a released UP YOLO26s detection package")
    with Image.open(image) as im:
        pixels = np.asarray(im.convert("RGB"))
    h, w = pixels.shape[:2]
    size, stride = meta["imgsz"], meta["stride"]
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
    tensor = (
        torch.from_numpy(padded).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255
    )
    with torch.inference_mode():
        rows = model(tensor)[0].cpu()
    rows = rows[rows[:, 4] > confidence]
    ph, pw = padded.shape[:2]
    gain = min(ph / h, pw / w)
    for axis, limit, pad in [
        (0, w, round((pw - w * gain) / 2 - 0.1)),
        (1, h, round((ph - h * gain) / 2 - 0.1)),
    ]:
        rows[:, axis:4:2] = ((rows[:, axis:4:2] - pad) / gain).clamp(0, limit)
    return {
        "image": image.name,
        "width": w,
        "height": h,
        "detections": [
            {
                "xyxy": row[:4],
                "score": row[4],
                "class_id": int(row[5]),
                "label": meta["names"][int(row[5])],
            }
            for row in rows.tolist()
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("package", type=Path)
    p.add_argument("image", type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--confidence", type=float, default=0.25)
    a = p.parse_args()
    print(json.dumps(predict(a.package, a.image, a.device, a.confidence)))
