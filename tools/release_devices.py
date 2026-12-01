"""Keep single-device detector traces portable after a CPU export."""

import torch


def bind_detector_devices(model):
    """Bind traced grid/stride factories to the method's first feature tensor."""
    for module in model.modules():
        for method in module._c._method_names():
            graph = module._c._get_method(method).graph
            for node in list(graph.nodes()):
                if node.kind() != "prim::Constant":
                    continue
                device = node.output()
                if device.type().kind() != "DeviceObjType":
                    continue
                inputs = [v for v in graph.inputs() if v.type().kind() == "TensorType"]
                # A future, intentional host transfer must not be silently redirected.
                supported = all(
                    u.user.kind() in {"aten::arange", "aten::full"}
                    or (
                        u.user.kind() == "aten::to"
                        and u.offset == 1
                        and u.user.inputsAt(0).node().kind() == "prim::Constant"
                    )
                    for u in device.uses()
                )
                if (
                    device.toIValue() != torch.device("cpu")
                    or not inputs
                    or not supported
                ):
                    raise ValueError(f"Unsupported device binding in {method}: {node}")
                query = graph.create("prim::device", [inputs[0]])
                query.output().setType(device.type())
                query.insertBefore(node)
                device.replaceAllUsesWith(query.output())
                node.destroy()
            graph.lint()
