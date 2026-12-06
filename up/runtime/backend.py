"""按平台选择 PyTorch 设备接口、通信后端和 UP 专用算子。"""

import importlib
import os

import torch

# 注册名映射到设备类型、通信后端和可选的 PyTorch 设备扩展。
_PLATFORMS = {
    "nvidia": ("cuda", "nccl", None),
    "ascend_npu": ("npu", "hccl", "torch_npu"),
    "cambricon_mlu": ("mlu", "cncl", "torch_mlu"),
    "metax_cuda": ("cuda", "nccl", None),
}
_runtime = None
_backend_classes = {
    "ascend_npu": "up.platform.ascend_npu.runtime",
    "cambricon_mlu": "up.platform.cambricon_mlu.runtime",
}


class RuntimeBackend:
    """进程内的设备与通信配置。platform 区分共用同一设备类型的厂商。"""

    def __init__(self, platform, *, purpose="training"):
        """加载注册平台的设备模块。purpose 区分训练和独立推理。"""
        if platform not in _PLATFORMS:
            raise ValueError("Unknown runtime.platform: {}".format(platform))
        if purpose not in ("training", "inference"):
            raise ValueError("purpose must be training or inference")
        self.platform = platform
        self.purpose = purpose
        self._native_ops = None
        self._native_checked = False
        self._bound = False
        self.pid = os.getpid()
        self.device_type, self.dist_backend, extension = _PLATFORMS[platform]
        if extension is not None:
            # 先导入 torch_npu/torch_mlu 注册设备，之后才能取得 torch.npu/torch.mlu。
            try:
                importlib.import_module(extension)
            except ImportError as error:
                raise RuntimeError(
                    "{} requires a matching {} installation: {}".format(
                        platform, extension, error
                    )
                ) from error
        self.module = getattr(torch, self.device_type, None)
        if self.module is None:
            raise RuntimeError(
                "{} does not provide torch.{}".format(platform, self.device_type)
            )

    @property
    def device(self):
        """返回当前进程的 torch.device，设备索引按可见卡编号。"""
        self._check_native_extension()
        self._bound = True
        return torch.device(self.device_type, self.module.current_device())

    @property
    def amp(self):
        """返回当前设备的 autocast 和 GradScaler 接口。"""
        self._bound = True
        return self.module.amp

    @property
    def dataloader_pin_memory(self):
        return self.module.is_available()

    def set_device(self, local_rank):
        """按 local_rank 绑定可见设备。设备不可用或编号越界时抛出异常。"""
        if not self.module.is_available():
            raise RuntimeError(
                "{} is unavailable in this PyTorch environment".format(self.platform)
            )
        if local_rank < 0 or local_rank >= self.module.device_count():
            raise RuntimeError(
                "Local rank {} exceeds visible device count".format(local_rank)
            )
        self._check_native_extension()
        self.module.set_device(local_rank)
        self._bound = True

    def _check_native_extension(self):
        # C500 jobs must use the compiled UP operators. Check once per process,
        # before DDP/model creation; importing UP or querying capabilities stays lazy.
        if self.platform == "metax_cuda" and not self._native_checked:
            from up.platform.metax_cuda.native_ops import require_native_extension

            require_native_extension()
            self._native_checked = True

    @property
    def native_ops(self):
        """首次访问时按 platform 加载 NativeOps，后续调用复用同一实例。"""
        if self._native_ops is None:
            from up.platform.native import build_native_ops

            self._native_ops = build_native_ops(self)
        self._bound = True
        return self._native_ops

    def sync_batch_norm(
        self, input, weight, bias, mean, variance, eps, momentum, group
    ):
        """在 group 内同步 BatchNorm，更新 TaskBN 传入的均值和方差。"""
        import torch.distributed as dist
        from torch.nn.modules._functions import SyncBatchNorm

        return SyncBatchNorm.apply(
            input,
            weight,
            bias,
            mean,
            variance,
            eps,
            momentum,
            group,
            dist.get_world_size(group),
        )

    def memory_available(self, device, needed_memory, reserve_bytes=0.5 * 1024**3):
        """判断扣除预留量后的显存是否充足。容量和预留量均按字节计算。"""
        if device.type == "cpu" or not self.module.is_available():
            return False
        total = self.module.get_device_properties(device.index).total_memory
        allocated = self.module.memory_allocated(device)
        return needed_memory < total - allocated - reserve_bytes

    def configure_dnn(self, options=None, legacy_nocudnn=None):
        """应用配方中的 DNN 开关。非 CUDA 设备遇到显式设置时报告不支持。"""
        options = dict(options or {})
        valid = {"enabled", "benchmark", "deterministic", "allow_tf32"}
        if set(options) - valid or any(
            type(value) is not bool for value in options.values()
        ):
            raise ValueError("runtime.dnn accepts boolean {}".format(sorted(valid)))
        if legacy_nocudnn:
            if options.get("enabled") is True:
                raise ValueError("--nocudnn conflicts with runtime.dnn.enabled=true")
            options["enabled"] = False
        elif legacy_nocudnn is not None and self.device_type == "cuda":
            # Preserve the original Runner default without overriding explicit YAML.
            options.setdefault("enabled", True)
        if not options:
            return
        if self.device_type != "cuda":
            raise NotImplementedError(
                "{}: runtime.dnn {} needs a verified vendor policy; "
                "cuDNN flags cannot control CANN/CNNL".format(
                    self.platform, sorted(options)
                )
            )
        api = torch.backends.cudnn
        for name in options:
            if not hasattr(api, name):
                raise NotImplementedError(
                    "{} does not expose the DNN policy {}".format(self.platform, name)
                )
        for name, value in options.items():
            setattr(api, name, value)
        if "allow_tf32" in options:
            # Convolution and GEMM have separate TF32 switches in CUDA-compatible
            # Torch. A recipe that disables TF32 must apply to both paths.
            torch.backends.cuda.matmul.allow_tf32 = options["allow_tf32"]

    def dnn_state(self):
        """Report the numerical policy exposed by this backend."""
        if self.device_type != "cuda":
            return {}
        return {
            "benchmark": torch.backends.cudnn.benchmark,
            "deterministic": torch.backends.cudnn.deterministic,
            "cudnn_tf32": torch.backends.cudnn.allow_tf32,
            "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
        }

    def configure_determinism(self, enabled):
        """Set the algorithm and device-library policies for deterministic training."""
        torch.use_deterministic_algorithms(enabled, warn_only=enabled)
        if self.device_type == "cuda":
            self.configure_dnn({"deterministic": enabled})
            if enabled:
                os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
            else:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def register_backend(
    platform,
    *,
    device_type,
    dist_backend,
    extension=None,
    backend_class=RuntimeBackend,
    replace=False,
):
    """在 setup_runtime 选择平台前注册设备类型、通信后端和可选的 SDK 扩展。

    backend_class 可覆盖厂商特有的设备接口。替换已有注册项时传入 replace=True。
    """
    if _runtime is not None and _runtime.platform == platform:
        raise RuntimeError(
            "Register device adapters before setup_runtime selects that platform"
        )
    if platform in _PLATFORMS and not replace:
        raise ValueError("Platform already registered: " + platform)
    _PLATFORMS[platform] = (device_type, dist_backend, extension)
    _backend_classes[platform] = backend_class


def _create_runtime(platform, purpose):
    backend_class = _backend_classes.get(platform, RuntimeBackend)
    # Resolve only the selected built-in adapter. External registrations take precedence.
    if isinstance(backend_class, str):
        backend_class = importlib.import_module(backend_class).Backend
    return backend_class(platform, purpose=purpose)


def setup_runtime(config, opts=None, *, purpose="training"):
    """在启动工作进程前应用配置覆盖项，按 runtime.platform 选择后端。"""
    if opts:
        from up.utils.general.cfg_helper import merge_opts_into_cfg

        config = merge_opts_into_cfg(opts, config)
    platform = config.get("runtime", {}).get("platform", "nvidia")
    expected = _PLATFORMS.get(platform)
    device = config.get("runtime", {}).get("device")
    if expected and device is not None and str(device).split(":")[0] != expected[0]:
        raise ValueError(
            "runtime.device={} conflicts with runtime.platform={}; expected {}".format(
                device, platform, expected[0]
            )
        )
    global _runtime
    # fork/spawn workers own their context; never retain a parent's device handle.
    if _runtime is not None and _runtime.pid != os.getpid():
        _runtime = None
    if _runtime is not None and (_runtime.platform, _runtime.purpose) != (
        platform,
        purpose,
    ):
        if _runtime._bound:
            raise RuntimeError(
                "The active platform/purpose is fixed; start a new process to change it"
            )
        _runtime = None
    if _runtime is None:
        _runtime = _create_runtime(platform, purpose)
    return _runtime


def get_runtime():
    global _runtime
    if _runtime is not None and _runtime.pid != os.getpid():
        _runtime = _create_runtime(_runtime.platform, _runtime.purpose)
    if _runtime is None:
        _runtime = _create_runtime("nvidia", "training")
    return _runtime
