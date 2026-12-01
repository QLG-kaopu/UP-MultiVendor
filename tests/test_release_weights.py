import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from tools.archive_digest import authenticate
from tools.package_yolo26 import build
from up.apis.inference import BaseInference
from up.tasks.det.plugins.yolo26.utils.inference_helper import YOLO26Inference


class ReleaseWeights(unittest.TestCase):
    def test_wrong_archive_rejected_before_deserialization(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.pth"
            path.write_bytes(b"not the approved checkpoint")
            output = path.with_suffix(".ts")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                build(path, "0" * 64, None, None, output, task="detect")
            self.assertFalse(output.exists())
            with path.open("rb") as stream:
                authenticate(stream, hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(stream.read(), b"not the approved checkpoint")

    def test_inference_requires_complete_weights(self):
        for restore in (BaseInference.resume, YOLO26Inference.resume):
            model = torch.nn.Linear(3, 2)
            ctx = SimpleNamespace(detector=model, saver=Mock(), ckpt="fixture")
            correct = model.state_dict()
            ctx.saver.load_checkpoint.return_value = {
                "ema": {"ema_state_dict": correct}
            }
            restore(ctx)
            for wrong in (
                {},
                {"weight": correct["weight"]},
                dict(correct, weight=torch.zeros(1, 3)),
                dict(correct, other=torch.ones(1)),
            ):
                with self.subTest(restore=restore.__qualname__, keys=list(wrong)):
                    ctx.saver.load_checkpoint.return_value = {"model": wrong}
                    with self.assertRaises(RuntimeError):
                        restore(ctx)
