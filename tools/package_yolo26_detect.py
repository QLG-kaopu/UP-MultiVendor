"""Publish a trusted final UP detection checkpoint as a standalone TorchScript model."""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def build(checkpoint, expected_sha, config, source, output):
    from up.tasks.det.plugins.yolo26.utils.source_helper import load_source

    with checkpoint.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
        if digest.hexdigest() != expected_sha:
            raise ValueError("Checkpoint SHA-256 differs from the verified result")
        stream.seek(0)
        # Training archives contain optimizer and RNG objects; authenticate first.
        payload = torch.load(stream, weights_only=False, map_location="cpu")
    cfg = json.loads(config.read_text(encoding="utf-8"))
    (module,) = cfg["net"]
    spec = module["kwargs"]
    if (module["type"], spec["task"], spec["recipe"]["model"]) != (
        "official_yolo26",
        "detect",
        "yolo26s.yaml",
    ):
        raise ValueError("Expected the official UP YOLO26s detection configuration")
    load_source(source, spec["package_sha256"])
    from ultralytics.nn.tasks import DetectionModel

    network = DetectionModel(spec["recipe"]["model"], nc=spec["classes"], verbose=False)
    prefix = module["name"] + ".network."
    state = payload["ema"]["ema_state_dict"]
    if not state or not all(key.startswith(prefix) for key in state):
        raise ValueError("Expected a complete UP detection EMA state")
    network.load_state_dict(
        {key[len(prefix) :]: v for key, v in state.items()}, strict=True
    )
    network.eval()
    head = network.model[-1]
    if not head.end2end or len(spec["names"]) != head.nc:
        raise ValueError("Detection head and class mapping do not agree")
    head.export, head.dynamic, head.format = True, True, "torchscript"
    side = int(spec["recipe"]["imgsz"])
    stride = int(network.stride.max())
    metadata = dict(
        format="up-yolo26s-detect-v1",
        checkpoint_sha256=expected_sha,
        imgsz=side,
        stride=stride,
        names=spec["names"],
        weights="ema",
    )
    with torch.inference_mode():
        example = torch.zeros(1, 3, side, side)
        graph = torch.jit.trace(network, example, check_trace=False)
        # The released graph must also rebuild anchors for rectangular letterbox inputs.
        for h, w in [(side, side), (side // 2, side), (side, stride)]:
            tensor = torch.linspace(0, 1, 3 * h * w).reshape(1, 3, h, w)
            torch.testing.assert_close(graph(tensor), network(tensor))
        with output.open("xb") as f:
            torch.jit.save(graph, f, _extra_files={"up.json": json.dumps(metadata)})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument(
        "--config", required=True, type=Path, help="Archived running_config.json"
    )
    p.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Pinned detection source at build time",
    )
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    build(a.checkpoint, a.sha256, a.config, a.source, a.output)
