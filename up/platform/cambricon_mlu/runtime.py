"""Cambricon MLU runtime entry selected by runtime.platform=cambricon_mlu."""

import warnings

import torch

from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    """Use torch_mlu for device management and CNCL for collectives."""

    @property
    def dataloader_pin_memory(self):
        return False

    def configure_dnn(self, options=None, legacy_nocudnn=None):
        """Apply the supported CNNL and MLU matmul policies."""
        options = dict(options or {})
        supported = {"benchmark", "deterministic", "allow_tf32", "conv_allow_tf32"}
        if legacy_nocudnn or set(options) - supported:
            raise NotImplementedError("Unsupported MLU runtime.dnn option")
        if any(type(value) is not bool for value in options.values()):
            raise ValueError("MLU runtime DNN options must be boolean")
        if not options:
            return

        if options.get("benchmark"):
            warnings.warn(
                "CNNL selects convolution algorithms internally; "
                "runtime.dnn.benchmark=True has no effect on MLU590.",
                RuntimeWarning,
                stacklevel=2,
            )

        if "deterministic" in options:
            torch.backends.cnnl.deterministic = options["deterministic"]
        if "allow_tf32" in options:
            torch.backends.mlu.matmul.allow_tf32 = options["allow_tf32"]
        convolution = options.get("conv_allow_tf32", options.get("allow_tf32"))
        if convolution is not None:
            torch.backends.cnnl.allow_tf32 = convolution

    def dnn_state(self):
        return {
            "deterministic": torch.backends.cnnl.deterministic,
            "cnnl_tf32": torch.backends.cnnl.allow_tf32,
            "matmul_tf32": torch.backends.mlu.matmul.allow_tf32,
        }

    def configure_determinism(self, enabled):
        super().configure_determinism(enabled)
        self.configure_dnn({"deterministic": enabled})
