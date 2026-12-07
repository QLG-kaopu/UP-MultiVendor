from up.platform import ascend_npu, cambricon_mlu, metax_cuda, nvidia  # noqa: F401

from .backend import get_runtime, register_backend, setup_runtime

__all__ = ["get_runtime", "setup_runtime", "register_backend"]
