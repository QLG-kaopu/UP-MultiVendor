"""Publish a trusted final UP YOLO26s EMA checkpoint for standalone inference."""

import argparse
import json
from pathlib import Path

import torch
import yaml

if __package__:
    from .archive_digest import authenticate
    from .release_devices import bind_detector_devices
else:
    from archive_digest import authenticate
    from release_devices import bind_detector_devices


def build(checkpoint, expected_sha, config, source, output, *, task):
    from up.tasks.det.plugins.yolo26.utils.source_helper import load_source

    with checkpoint.open("rb") as stream:
        authenticate(stream, expected_sha)
        # Training archives contain optimizer and RNG objects; authenticate first.
        payload = torch.load(stream, weights_only=False, map_location="cpu")
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    (module,) = cfg["net"]
    spec = module["kwargs"]
    if (module["type"], spec["task"], spec["recipe"]["model"]) != (
        "official_yolo26",
        task,
        {"detect": "yolo26s.yaml", "classify": "yolo26s-cls.yaml"}[task],
    ):
        raise ValueError(f"Expected the official UP YOLO26s {task} configuration")
    load_source(source, spec["package_sha256"])
    from ultralytics.nn.tasks import ClassificationModel, DetectionModel

    cls = DetectionModel if task == "detect" else ClassificationModel
    network = cls(spec["recipe"]["model"], nc=spec["classes"], verbose=False)
    prefix = module["name"] + ".network."
    state = payload["ema"]["ema_state_dict"]
    if not state or not all(key.startswith(prefix) for key in state):
        raise ValueError("Expected a complete UP EMA state")
    network.load_state_dict(
        {key[len(prefix) :]: v for key, v in state.items()}, strict=True
    )
    network.eval()
    head = network.model[-1]
    if len(spec["names"]) != spec["classes"]:
        raise ValueError("Class mapping does not match the network")
    head.export = True
    side = int(spec["recipe"]["imgsz"])
    metadata = dict(
        format=f"up-yolo26s-{task}-v1",
        checkpoint_sha256=expected_sha,
        imgsz=side,
        names=spec["names"],
        weights="ema",
    )
    shapes = [(side, side)]
    if task == "detect":
        if not head.end2end or head.nc != spec["classes"]:
            raise ValueError("Expected the YOLO26 end-to-end detection head")
        head.dynamic, head.format = True, "torchscript"
        metadata["stride"] = int(network.stride.max())
        shapes.extend([(side // 2, side), (side, metadata["stride"])])
    with torch.inference_mode():
        example = torch.zeros(1, 3, side, side)
        graph = torch.jit.trace(network, example, check_trace=False)
        if task == "detect":
            bind_detector_devices(graph)
        # The released graph must also rebuild anchors for rectangular letterbox inputs.
        for h, w in shapes:
            tensor = torch.linspace(0, 1, 3 * h * w).reshape(1, 3, h, w)
            torch.testing.assert_close(graph(tensor), network(tensor))
        with output.open("xb") as f:
            torch.jit.save(graph, f, _extra_files={"up.json": json.dumps(metadata)})


def main(task=None):
    p = argparse.ArgumentParser(description=__doc__)
    if task is None:
        p.add_argument("--task", required=True, choices=("detect", "classify"))
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--sha256", required=True)
    p.add_argument(
        "--config",
        required=True,
        type=Path,
        help="Archived running config (JSON or YAML)",
    )
    p.add_argument(
        "--source",
        required=True,
        type=Path,
        help="Pinned task source at build time",
    )
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    build(a.checkpoint, a.sha256, a.config, a.source, a.output, task=task or a.task)


if __name__ == "__main__":
    main()
