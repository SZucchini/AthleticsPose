from types import SimpleNamespace

import numpy as np
import pytest

from athleticspose.datasets.dynamic_dataset import DynamicMotionDataset3D
from athleticspose.utils import denormalize_kpts, normalize_kpts


def test_depth_and_root_motion_do_not_supply_xy_scale():
    markers = np.zeros((2, 17, 3), dtype=np.float32)
    markers[1, :, :2] = [3, 4]
    markers[:, 1, 2] = 2
    with pytest.raises(ValueError, match="XY scale"):
        normalize_kpts(markers)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_xy_scale(value):
    markers = np.ones((2, 17, 3), dtype=np.float32)
    markers[0, 1, 0] = value
    with pytest.raises(ValueError, match="XY scale"):
        normalize_kpts(markers)


def test_small_valid_clip_with_zero_padding():
    markers = np.zeros((2, 17, 3), dtype=np.float32)
    markers[0, 1] = [1e-9, 0, 2e-9]
    normalized, scale = normalize_kpts(markers)
    assert scale == markers[0, 1, 0]
    np.testing.assert_array_equal(normalized[0, 1], [1, 0, 2])
    np.testing.assert_array_equal(denormalize_kpts(normalized, scale), markers)


@pytest.mark.parametrize("invalid", ["2D", "3D"])
def test_dataset_reports_bad_clip_and_source(tmp_path, invalid):
    name = "sprint/S00/20250125_00_0"
    xy = tmp_path / "gt_markers2d_by_cam" / name
    xyz = tmp_path / "gt_markers3d_by_cam" / name
    for path in (xy, xyz):
        path.parent.mkdir(parents=True)
    good = np.ones((2, 17, 3), dtype=np.float32)
    good[:, 1, 0] = 2
    bad = np.ones_like(good)
    np.save(xy, bad if invalid == "2D" else good)
    np.savez(xyz, markers_h36m=bad if invalid == "3D" else good, p2mm=np.ones(2))
    cfg = SimpleNamespace(data_root=str(tmp_path), clip_length=2, stride_test=2, test_subjects=["S00"])
    dataset = DynamicMotionDataset3D(cfg, split="test")
    source = "20250125_00_0.npy" if invalid == "2D" else "20250125_00_0.npz"
    with pytest.raises(ValueError, match=rf"{invalid} clip 0 .*{source}.*XY scale"):
        dataset[0]
