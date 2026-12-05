"""Ascend NPU runtime entry selected by runtime.platform=ascend_npu."""

from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    """Use torch.npu for device operations and HCCL for process groups."""
