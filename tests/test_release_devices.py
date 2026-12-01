import io
import unittest

import torch

from tools.release_devices import bind_detector_devices


class Grid(torch.nn.Module):
    def forward(self, image):
        return image + torch.arange(image.shape[-1], device=image.device)


class HostTransfer(torch.nn.Module):
    def forward(self, image):
        return image.cpu()


class ReleaseDevicesTest(unittest.TestCase):
    def test_serialized_grid_uses_input_device_and_dynamic_size(self):
        image = torch.ones(2, 5)
        model = torch.jit.trace(Grid(), image)
        bind_detector_devices(model)
        stream = io.BytesIO()
        torch.jit.save(model, stream)
        stream.seek(0)
        released = torch.jit.load(stream)
        torch.testing.assert_close(released(image), Grid()(image))
        # CI has no GPU. A CPU factory cannot be added to this meta-device input.
        output = released(torch.ones(3, 7, device="meta"))
        self.assertEqual((output.device.type, tuple(output.shape)), ("meta", (3, 7)))

    def test_does_not_rewrite_explicit_host_transfer(self):
        model = torch.jit.trace(HostTransfer(), torch.ones(1))
        with self.assertRaisesRegex(ValueError, "Unsupported device binding"):
            bind_detector_devices(model)
