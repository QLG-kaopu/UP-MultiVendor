"""NVIDIA CUDA 运行时沿用启动命令选择的进程创建方式。"""

from up.runtime.backend import RuntimeBackend


class Backend(RuntimeBackend):
    required_start_method = None
