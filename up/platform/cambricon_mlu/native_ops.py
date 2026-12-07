"""NativeOps bindings for Cambricon MLU.

See up.platform.native.NativeOps for input, output and gradient contracts.
"""

from up.platform import torch_native
from up.platform.native import NativeOps as NativeOpsContract

from . import region_ops
from .nms import nms


class NativeOps(NativeOpsContract):
    """Use registered MLU operators where compatible with UP semantics."""

    nms = staticmethod(nms)
    naive_nms = staticmethod(torch_native.naive_nms)
    overlap = staticmethod(torch_native.overlap)
    sigmoid_focal = staticmethod(torch_native.sigmoid_focal)

    roi_align = staticmethod(region_ops.roi_align)
    psroi_align = staticmethod(region_ops.psroi_align)
    psroi_pool = staticmethod(region_ops.psroi_pool)
    deform_conv = staticmethod(region_ops.deform_conv)
