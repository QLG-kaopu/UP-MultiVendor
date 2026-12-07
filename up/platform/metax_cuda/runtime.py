"""沐曦 MACA PyTorch 运行时。"""

from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    """MACA PyTorch 提供 CUDA 兼容的设备接口。"""
