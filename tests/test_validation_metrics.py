import unittest
from unittest.mock import Mock, patch

import torch

from athleticspose.plmodules.linghtning_module import LightningPose3D


class ValidationMetricsTest(unittest.TestCase):
    def test_partial_batch_keeps_equal_clip_weights(self):
        with patch("athleticspose.plmodules.linghtning_module.MotionAGFormer", return_value=torch.nn.Identity()):
            module = LightningPose3D(Mock())
        poses = torch.randn(3, 5, 17, 3, generator=torch.Generator().manual_seed(42))
        poses[:, :, 0] = 0
        target = poses.clone()
        target[2, :, 3, 0] += 2
        valid = torch.tensor([[5], [5], [2]])
        p2mm = torch.ones(3, 5)
        p2mm[2, 2:] = 0
        batch = poses, target, p2mm, torch.ones(3), valid

        def validate(batch_size):
            with patch.object(module, "log") as log:
                for i in range(0, len(poses), batch_size):
                    module.validation_step(tuple(t[i : i + batch_size] for t in batch), i // batch_size)
                module.on_validation_epoch_end()
                return {name: value for (name, value), _ in log.call_args_list}

        reference = validate(1)
        for size in (2, 3):
            metrics = validate(size)
            for key in ("val/epoch/mpjpe", "val/epoch/pa_mpjpe"):
                with self.subTest(size=size, key=key):
                    self.assertAlmostEqual(metrics[key], reference[key], places=6)
