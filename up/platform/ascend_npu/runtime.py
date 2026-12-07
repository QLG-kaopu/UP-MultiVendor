"""Ascend NPU device, HCCL and convolution precision policies."""

import warnings

import torch

from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    """Apply CANN policies using the registered torch.npu module."""

    def configure_dnn(self, options=None, legacy_nocudnn=None):
        options = dict(options or {})
        supported = {
            "enabled",
            "benchmark",
            "deterministic",
            "allow_tf32",
            "conv_allow_tf32",
        }
        if set(options) - supported or any(
            type(value) is not bool for value in options.values()
        ):
            raise ValueError("Invalid Ascend runtime.dnn option")
        if legacy_nocudnn or options.get("enabled") is False:
            raise NotImplementedError("Ascend requires CANN")
        if options.get("benchmark"):
            warnings.warn(
                "CANN selects its convolution algorithms internally",
                RuntimeWarning,
                stacklevel=2,
            )
        if "allow_tf32" in options:
            self.module.matmul.allow_hf32 = options["allow_tf32"]
        convolution = options.get("conv_allow_tf32", options.get("allow_tf32"))
        if convolution is not None:
            self.module.conv.allow_hf32 = convolution
        if "deterministic" in options:
            self.configure_determinism(options["deterministic"])

    def configure_determinism(self, enabled):
        torch.use_deterministic_algorithms(enabled, warn_only=enabled)
        if enabled:
            self.module.config.allow_internal_format = False

    def dnn_state(self):
        return {
            "npu_conv_hf32": bool(self.module.conv.allow_hf32),
            "npu_matmul_hf32": bool(self.module.matmul.allow_hf32),
            "deterministic": torch.are_deterministic_algorithms_enabled(),
        }
