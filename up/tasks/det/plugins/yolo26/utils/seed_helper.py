"""Seed policy specific to the pinned YOLO26 recipe."""

from up.runtime import get_runtime

from .source_helper import load_source


def initialize_seed(config, rank):
    """Preserve official seed + 1 + rank and its deterministic-algorithm flags."""
    source = config["official"]
    load_source(source["source"], source["package_sha256"])
    from ultralytics.utils.torch_utils import init_seeds

    options = config["runtime"]
    seed = options["random_seed"] + 1 + rank
    init_seeds(seed, deterministic=options["deterministic"])
    runtime = get_runtime()
    if runtime.device_type != "cuda":
        runtime.module.manual_seed(seed)
        if hasattr(runtime.module, "manual_seed_all"):
            runtime.module.manual_seed_all(seed)
        if options["deterministic"]:
            runtime.configure_dnn({"deterministic": True})
