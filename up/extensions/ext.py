"""Load only the selected vendor's compiled UP kernels, on first use."""

import importlib

from up.platform.native import load_native_extension as load_extension
from up.runtime import get_runtime


def import_binary(platform, module_name, *, fallback=None, nms_kernels=()):
    """加载按 up/extensions/csrc 编译的模块，校验 Python 封装使用的入口。"""
    for name in (module_name, fallback) if fallback else (module_name,):
        try:
            extension = importlib.import_module(name)
            break
        except ModuleNotFoundError as error:
            if error.name not in (name, name.rpartition(".")[0]):
                raise
    else:
        raise RuntimeError(
            f"{platform} native extension is not built. Run UP_BUILD_PLATFORM={platform} "
            "python setup.py build_ext --inplace in the matching vendor environment"
        )
    required = {
        "roi_align": ("forward_avg_cuda", "backward_avg_cuda"),
        "psroi_align": ("forward_cuda", "backward_cuda"),
        "psroi_pooling": ("forward_cuda", "backward_cuda"),
        "deform_conv_v1": (
            "forward_cuda",
            "backward_input_cuda",
            "backward_parameters_cuda",
        ),
        "naive_nms": ("gpu_nms", "cpu_nms", *nms_kernels),
        "softer_nms": ("cpu_softer_nms",),
        "focal_loss": (
            "sigmoid_forward_cuda",
            "sigmoid_backward_cuda",
            "softmax_forward_cuda",
            "softmax_backward_cuda",
        ),
        "cross_focal_loss": (
            "cross_sigmoid_forward_cuda",
            "cross_sigmoid_backward_cuda",
        ),
        "overlaps": ("iou",),
        "iou3d_nms": (
            "boxes_iou_bev_gpu",
            "boxes_overlap_bev_gpu",
            "nms_gpu",
            "nms_normal_gpu",
        ),
        "roiaware_pool3d": ("forward", "backward", "points_in_boxes_gpu"),
        "roipoint_pool3d": ("forward",),
    }
    missing = [
        group + "." + name
        for group, names in required.items()
        for name in names
        if not callable(getattr(getattr(extension, group, None), name, None))
    ]
    if missing:
        raise RuntimeError(f"{platform} native extension lacks: {', '.join(missing)}")
    return extension


class _LazyExtension:
    def __init__(self, name):
        self.name = name

    def __getattr__(self, name):
        # 共用原 Python/autograd 包装，但只加载当前厂商编译的内核。
        extension = load_extension(get_runtime().platform)
        return getattr(getattr(extension, self.name), name)


roi_align = _LazyExtension("roi_align")
psroi_align = _LazyExtension("psroi_align")
psroi_pooling = _LazyExtension("psroi_pooling")
naive_nms = _LazyExtension("naive_nms")
softer_nms = _LazyExtension("softer_nms")
deform_conv_v1 = _LazyExtension("deform_conv_v1")
focal_loss = _LazyExtension("focal_loss")
cross_focal_loss = _LazyExtension("cross_focal_loss")
overlaps = _LazyExtension("overlaps")
roipoint_pool3d = _LazyExtension("roipoint_pool3d")
roiaware_pool3d = _LazyExtension("roiaware_pool3d")
iou3d_nms = _LazyExtension("iou3d_nms")
