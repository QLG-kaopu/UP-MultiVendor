import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from up.utils.general.yaml_loader import load_yaml


class InferenceConfigTest(unittest.TestCase):
    def test_only_selected_bindings_are_required_after_include(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "paths.yaml").write_text(
                "train: ${TRAIN_ROOT}\nmodel: ${MODEL_SOURCE}\n", encoding="utf-8"
            )
            recipe = root / "task.yaml"
            recipe.write_text(
                "data: !include paths.yaml//train\n"
                "inference: {source: !include paths.yaml//model}\n",
                encoding="utf-8",
            )
            with patch.dict(os.environ, {"MODEL_SOURCE": "/model"}, clear=True):
                self.assertEqual(
                    load_yaml(recipe, for_inference=True), {"source": "/model"}
                )
                with self.assertRaisesRegex(ValueError, "TRAIN_ROOT"):
                    load_yaml(recipe)
            with patch.dict(os.environ, {"TRAIN_ROOT": "/data"}, clear=True):
                self.assertEqual(load_yaml(recipe), {"data": "/data"})
                with self.assertRaisesRegex(ValueError, "MODEL_SOURCE"):
                    load_yaml(recipe, for_inference=True)

    def test_legacy_recipe_can_be_used_for_inference(self):
        with tempfile.TemporaryDirectory() as directory:
            recipe = Path(directory) / "legacy.yaml"
            recipe.write_text("net: [{type: resnet50}]\n", encoding="utf-8")
            self.assertEqual(load_yaml(recipe), load_yaml(recipe, for_inference=True))
