import importlib
import unittest
from unittest.mock import Mock, patch

import torch

from up.extensions.ext import import_binary, load_extension
from up.platform import native, ops
from up.runtime import backend


class PlatformRegistrationTest(unittest.TestCase):
    def setUp(self):
        state = patch.object(backend, "_runtime", None)
        state.start()
        self.addCleanup(state.stop)

    def test_builtin_registration_selects_runtime_and_ops(self):
        import_module = importlib.import_module

        def import_with_vendor_sdk(name):
            if name in ("torch_npu", "torch_mlu"):
                return Mock()
            return import_module(name)

        for platform, device, collective in [
            ("nvidia", "cuda", "nccl"),
            ("metax_cuda", "cuda", "nccl"),
            ("ascend_npu", "npu", "hccl"),
            ("cambricon_mlu", "mlu", "cncl"),
        ]:
            with (
                self.subTest(platform=platform),
                patch.object(backend, "_runtime", None),
                patch.object(torch, device, create=True),
                patch.object(native, "load_native_extension") as extension,
                patch.object(
                    importlib, "import_module", side_effect=import_with_vendor_sdk
                ),
            ):
                runtime = backend.setup_runtime(
                    {"runtime": {"platform": platform, "device": device}},
                    purpose="inference",
                )
                if device == "cuda":
                    extension.assert_called_once_with(platform)
                else:
                    extension.assert_not_called()
                package = "up.platform." + platform
                self.assertEqual(type(runtime).__module__, package + ".runtime")
                self.assertEqual(
                    type(runtime.native_ops).__module__, package + ".native_ops"
                )
                self.assertEqual(runtime.dist_backend, collective)
                self.assertEqual(
                    runtime.required_start_method,
                    None if platform == "nvidia" else "spawn",
                )
                self.assertEqual(runtime.native_ops.purpose, "inference")
                self.assertIs(runtime.native_ops, runtime.native_ops)

    def test_new_platform_validates_registered_dependencies_before_binding(self):
        loader, factory = Mock(), Mock()
        with (
            patch.dict(backend._PLATFORMS),
            patch.dict(backend._backend_classes),
            patch.dict(native._FACTORIES),
            patch.object(torch, "test_device", create=True) as device,
        ):
            backend.register_backend(
                "new_card", device_type="test_device", dist_backend="example"
            )
            native.register_native_ops("new_card", factory, extension_loader=loader)
            self.addCleanup(load_extension.cache_clear)
            config = {"runtime": {"platform": "new_card"}}
            device.is_available.return_value = False
            with self.assertRaisesRegex(RuntimeError, "new_card is unavailable"):
                backend.setup_runtime(config)
            loader.assert_not_called()
            device.is_available.return_value = True
            loader.side_effect = [RuntimeError("missing kernel"), object()]
            with self.assertRaisesRegex(RuntimeError, "missing kernel"):
                backend.setup_runtime(config)
            factory.assert_not_called()
            device.set_device.assert_not_called()
            self.assertIsNone(backend._runtime)
            runtime = backend.setup_runtime(config)
            self.assertIs(backend.get_runtime(), runtime)
            self.assertIs(runtime.native_ops, factory.return_value)
            factory.assert_called_once_with("new_card", purpose="training")
            self.assertEqual(loader.call_count, 2)

    def test_setup_switches_purpose_and_platform_after_use(self):
        config = {"runtime": {"platform": "nvidia"}}
        with patch.object(torch, "cuda"), patch.object(native, "load_native_extension"):
            training = backend.setup_runtime(config)
            self.assertEqual(training.native_ops.purpose, "training")
            inference = backend.setup_runtime(config, purpose="inference")
            self.assertEqual(inference.native_ops.purpose, "inference")
            metax = backend.setup_runtime(
                {"runtime": {"platform": "metax_cuda"}}, purpose="inference"
            )
        self.assertIs(backend.get_runtime(), metax)
        self.assertEqual(metax.native_ops.platform, "metax_cuda")

    def test_compiled_up_extension_reports_missing_symbol(self):
        binary = Mock()
        binary.overlaps.iou = None
        with patch.object(importlib, "import_module", return_value=binary):
            with self.assertRaisesRegex(RuntimeError, r"example.*overlaps\.iou"):
                import_binary("example", "example._C")

    def test_unconfigured_process_does_not_select_a_vendor(self):
        with patch.dict("os.environ", PLATFORM=""):
            with self.assertRaisesRegex(ValueError, "runtime.platform or PLATFORM"):
                backend.setup_runtime({})

    def test_reading_runtime_cannot_initialize_a_worker(self):
        with patch.dict("os.environ", PLATFORM="nvidia"):
            with self.assertRaisesRegex(RuntimeError, "setup_runtime"):
                backend.get_runtime()
            with patch.object(backend, "_runtime", Mock(pid=-1)):
                with self.assertRaisesRegex(RuntimeError, "setup_runtime"):
                    backend.get_runtime()

    def test_device_conflict_is_reported_before_loading_the_sdk(self):
        with patch.object(backend, "initialize_runtime") as initialize:
            with self.assertRaisesRegex(ValueError, "expected mlu"):
                backend.setup_runtime(
                    {"runtime": {"platform": "cambricon_mlu", "device": "cuda:0"}}
                )
            initialize.assert_not_called()

    def test_registered_binary_loader_cannot_cross_vendors(self):
        from torch import _utils_internal

        load_extension.cache_clear()
        self.addCleanup(load_extension.cache_clear)
        for platform, maca, module in [
            ("nvidia", False, "up.extensions._C"),
            ("metax_cuda", True, "up.platform.metax_cuda._C"),
        ]:
            with (
                self.subTest(platform=platform),
                patch.object(_utils_internal, "USE_MACA", not maca, create=True),
                patch("up.extensions.ext.import_binary") as binary,
            ):
                with self.assertRaisesRegex(RuntimeError, "require"):
                    load_extension(platform)
                binary.assert_not_called()
                _utils_internal.USE_MACA = maca
                self.assertIs(load_extension(platform), binary.return_value)
                self.assertEqual(binary.call_args.args, (platform, module))
                self.assertIs(load_extension(platform), binary.return_value)
                binary.assert_called_once()

    def test_external_plugin_routes_model_calls_through_its_registration(self):
        factory = Mock()
        with (
            patch.dict(backend._PLATFORMS),
            patch.dict(backend._backend_classes),
            patch.dict(native._FACTORIES),
        ):
            backend.register_backend(
                "test_card", device_type="cpu", dist_backend="gloo"
            )
            native.register_native_ops("test_card", factory)
            backend.setup_runtime({"runtime": {"platform": "test_card"}})
            ops.nms("boxes", "scores", 0.6)
            ops.box_overlap("a", "b", "IoF")
            ops.sigmoid_focal_loss("p", "t", 1, 2, 0.25, 4, "none")
            factory.assert_called_once_with("test_card", purpose="training")
            factory.return_value.nms.assert_called_once_with("boxes", "scores", 0.6)
            factory.return_value.box_overlap.assert_called_once_with("a", "b", "IoF")
            factory.return_value.sigmoid_focal_loss.assert_called_once_with(
                "p", "t", 1, 2, 0.25, 4, "none"
            )
