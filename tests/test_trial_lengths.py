import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from athleticspose.datasets.dynamic_dataset import DynamicMotionDataset3D


class TrialLengthsTest(unittest.TestCase):
    def load_clip(self, frame_count, scale):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "hurdle" / "S01" / "20250125_00_0"
            xyz = Path(root) / "gt_markers3d_by_cam" / path.relative_to(root)
            xy = Path(root) / "gt_markers2d_by_cam" / path.relative_to(root)
            for dest in (xy, xyz):
                dest.parent.mkdir(parents=True)
            np.savez(xyz, markers_h36m=np.arange(6 * 17 * 3).reshape(6, 17, 3), p2mm=scale)
            np.save(xy, np.arange(frame_count * 17 * 3, dtype=np.float32).reshape(frame_count, 17, 3))
            cfg = SimpleNamespace(data_root=root, stride_test=3, clip_length=3, test_subjects=["S01"])
            return DynamicMotionDataset3D(cfg, split="test")[0]

    def test_mismatches_outside_first_clip(self):
        for count, shape in ((5, (6,)), (7, (6,)), (6, (5,)), (6, (6, 1))):
            with self.subTest(count=count, shape=shape):
                with self.assertRaisesRegex(ValueError, "20250125_00_0"):
                    self.load_clip(count, np.ones(shape))

    def test_matching_trial(self):
        sample = self.load_clip(6, np.arange(1, 7))
        np.testing.assert_array_equal(sample[2].numpy(), [1., 2., 3.])
