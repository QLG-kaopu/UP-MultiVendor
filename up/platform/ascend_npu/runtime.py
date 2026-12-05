"""Ascend NPU runtime entry selected by runtime.platform=ascend_npu."""

import torch
import torch.nn.functional as F

from up.runtime.backend import RuntimeBackend

_ORIG_CONV2D_FORWARD = None


def _install_odd_stride_fp32_conv2d_guard():
    """Work around CANN 8.5.0 MTE OOB (507015) on odd-sized FP32 1x1 strided convs.

    Slicing input[:, :, ::sh, ::sw] and running stride=(1, 1) is mathematically
    identical for unpadded 1x1 convolutions.
    """
    global _ORIG_CONV2D_FORWARD
    if _ORIG_CONV2D_FORWARD is not None:
        return
    orig = torch.nn.Conv2d._conv_forward
    _ORIG_CONV2D_FORWARD = orig

    def _safe_conv_forward(self, input, weight, bias):
        if (
            self.padding_mode == "zeros"
            and self.kernel_size == (1, 1)
            and self.padding == (0, 0)
            and (self.stride[0] > 1 or self.stride[1] > 1)
            and input.device.type == "npu"
            and input.dtype == torch.float32
            and not torch.npu.conv.allow_hf32
        ):
            sh, sw = self.stride
            if input.shape[2] % sh != 0 or input.shape[3] % sw != 0:
                return F.conv2d(
                    input[:, :, ::sh, ::sw].contiguous(),
                    weight,
                    bias,
                    (1, 1),
                    (0, 0),
                    self.dilation,
                    self.groups,
                )
        return orig(self, input, weight, bias)

    torch.nn.Conv2d._conv_forward = _safe_conv_forward


class Backend(RuntimeBackend):
    """Ascend NPU backend using torch.npu and HCCL."""

    def __init__(self, platform, *, purpose="training"):
        super().__init__(platform, purpose=purpose)
        self._dnn_options = {}
        self.allow_internal_format = True

    def configure_dnn(self, options=None, legacy_nocudnn=None):
        """Map runtime.dnn flags to CANN / torch_npu controls."""
        options = self._parse_dnn_options(options, legacy_nocudnn)
        if not options:
            return
        if options.get("enabled") is False:
            raise NotImplementedError("ascend_npu does not support disabling CANN")

        if "allow_tf32" in options:
            # torch_npu defaults conv.allow_hf32 to True; set both conv and matmul.
            allow = options["allow_tf32"]
            self.module.conv.allow_hf32 = allow
            self.module.matmul.allow_hf32 = allow
            if not allow:
                _install_odd_stride_fp32_conv2d_guard()

        if "deterministic" in options:
            torch.use_deterministic_algorithms(options["deterministic"], warn_only=True)
            if options["deterministic"]:
                # Route deterministic Conv/BN backward to aclnn instead of legacy ACLOP.
                self.module.config.allow_internal_format = False
                self.allow_internal_format = False

        self._dnn_options.update(options)

    def dnn_state(self):
        return {
            "npu_conv_hf32": bool(self.module.conv.allow_hf32),
            "npu_matmul_hf32": bool(self.module.matmul.allow_hf32),
            "npu_allow_internal_format": self.allow_internal_format,
        }
