import unittest
from unittest.mock import Mock

import torch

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
