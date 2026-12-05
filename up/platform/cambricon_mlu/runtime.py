"""Cambricon MLU runtime entry selected by runtime.platform=cambricon_mlu."""

from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    """Use torch.mlu for device operations and CNCL for process groups."""
