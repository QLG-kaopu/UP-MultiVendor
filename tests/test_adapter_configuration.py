import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from tools import prepare_training_init
from up.runtime import backend
from up.tasks.det.plugins.yolo11.runner import Yolo11Runner


class AdapterConfigurationTest(unittest.TestCase):
    def test_yolo11_reads_one_checkpoint_for_weights_and_resume_state(self):
        runner = object.__new__(Yolo11Runner)
        runner.saver, runner.ema, runner.model = Mock(), Mock(), Mock()
        runner.training, runner.execution = False, {}
        saved = {
            "model": {"weight": torch.ones(1)},
            "ema": {"updates": 8},
            "yolo11": {"successful_updates": 7, "amp_skips": 1, "best_metric": 0.4},
            "rank_states": [{"rank": 0}],
        }
        runner.saver.load_pretrain_or_resume.return_value = saved
        runner.resume_model()
        runner.saver.load_pretrain_or_resume.assert_called_once_with()
        runner.model.load.assert_called_once_with(saved["model"])
        runner.ema.load_state_dict.assert_called_once_with(saved["ema"])
        self.assertEqual(runner.successful_updates, 7)
        self.assertEqual(runner.amp_skips, 1)
        self.assertEqual(runner.best_metric, 0.4)
        self.assertEqual(runner._resume_states, saved["rank_states"])

    def test_initial_weight_receipt_describes_the_saved_constructor_state(self):
        network = torch.nn.Linear(1, 1)
        network.load_state_dict({"weight": torch.ones(1, 1), "bias": torch.zeros(1)})
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp, "init.pth")
            with (
                patch.object(
                    sys,
                    "argv",
                    ["init", "--config", "cfg", "--output", str(checkpoint)],
                ),
                patch(
                    "up.utils.general.yaml_loader.load_yaml", return_value={"net": []}
                ),
                patch("up.utils.env.gene_env.set_random_seed"),
                patch("up.models.model_helper.ModelHelper", return_value=network),
            ):
                prepare_training_init.main()
            receipt = json.loads(checkpoint.with_suffix(".pth.json").read_text())
            self.assertEqual(receipt["initialization"], "model_constructor")
            self.assertNotIn("pretrained", receipt)
            self.assertEqual(
                receipt["sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            )
            saved = torch.load(checkpoint, weights_only=True)["model"]
            torch.testing.assert_close(saved, network.state_dict())

    def test_default_runtime_uses_registered_factory(self):
        class DefaultAdapter(backend.RuntimeBackend):
            pass

        with (
            patch.object(backend, "_runtime", None),
            patch.dict(backend._PLATFORMS),
            patch.dict(backend._backend_classes),
        ):
            backend.register_backend(
                "nvidia",
                device_type="cuda",
                dist_backend="nccl",
                backend_class=DefaultAdapter,
                replace=True,
            )
            self.assertIsInstance(backend.get_runtime(), DefaultAdapter)
            self.assertIs(backend.get_runtime(), backend.setup_runtime({}))
