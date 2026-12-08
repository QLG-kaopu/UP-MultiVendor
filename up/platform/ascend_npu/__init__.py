from up.platform.native import register_native_ops
from up.runtime.backend import register_backend

register_backend(
    "ascend_npu",
    device_type="npu",
    dist_backend="hccl",
    device_module="torch_npu",
    backend_class=__name__ + ".runtime",
)
register_native_ops("ascend_npu", __name__ + ".native_ops:NativeOps")
