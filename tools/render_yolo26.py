"""Draw a saved YOLO26 prediction; does not load a model or annotations."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw


def render(image, prediction):
    with Image.open(image) as source:
        canvas = source.convert("RGB")
    if (Path(image).name, *canvas.size) != (
        prediction["image"],
        prediction["width"],
        prediction["height"],
    ):
        raise ValueError("Prediction is for a different image")
    draw = ImageDraw.Draw(canvas)
    for row in prediction.get("detections", ()):
        draw.rectangle(row["xyxy"], outline="lime", width=2)
        draw.text(row["xyxy"][:2], f"{row['label']} {row['score']:.2f}", fill="white")
    if "top5" in prediction:
        top = prediction["top5"][0]
        draw.text(
            (8, 8),
            f"{top['label']} {top['score']:.2f}",
            fill="white",
            stroke_width=1,
            stroke_fill="black",
        )
    return canvas


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("image", type=Path)
    p.add_argument("prediction", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    render(
        args.image, json.loads(args.prediction.read_text(encoding="utf-8-sig"))
    ).save(args.output)
