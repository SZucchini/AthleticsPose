from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from athleticspose.datasets.dynamic_dataset import DynamicMotionDataset3D


def trial(root, frames, stride=81):
    name = "sprint/S00/20250125_00_0"
    xyz = root / "gt_markers3d_by_cam" / name
    xy = root / "gt_markers2d_by_cam" / name
    for path in (xyz, xy):
        path.parent.mkdir(parents=True)
    markers = np.random.default_rng(0).normal(size=(frames, 17, 3)).astype(np.float32)
    np.savez(xyz, markers_h36m=markers, p2mm=np.arange(1, frames + 1))
    np.save(xy, markers)
    return SimpleNamespace(
        data_root=str(root), clip_length=81, stride_train=27, stride_test=stride, test_subjects=["S00"]
    )


@pytest.mark.parametrize("frames", [1, 80, 81, 82, 120, 121, 130, 162, 163])
def test_non_overlapping_evaluation_covers_each_frame_once(tmp_path, frames):
    cfg = trial(tmp_path, frames)
    dataset = DynamicMotionDataset3D(cfg, split="test")
    ids = []
    for i in range(len(dataset)):
        _, _, p2mm, _, valid_length = dataset[i]
        size = valid_length.item()
        ids.extend(p2mm[:size].tolist())
        assert len(p2mm) == 81
        assert not p2mm[size:].count_nonzero()
    assert ids == list(range(1, frames + 1))


def test_only_training_resamples_the_tail(tmp_path):
    cfg = trial(tmp_path, 130)
    with patch("athleticspose.utils.np.random.default_rng", side_effect=AssertionError("random test indices")):
        dataset = DynamicMotionDataset3D(cfg, split="test")
    assert dataset.get_clip_info(1)["frame_indices"] == list(range(81, 130))
    cfg.test_subjects = []
    with patch("athleticspose.utils.create_frame_indices", return_value=np.arange(81) % 76) as sample:
        DynamicMotionDataset3D(cfg, split="train")
    sample.assert_called_once_with(76, 81)


def test_overlapping_evaluation_stops_at_last_frame(tmp_path):
    dataset = DynamicMotionDataset3D(trial(tmp_path, 108, stride=27), split="test")
    assert [clip["frame_indices"] for clip in dataset.clips] == [list(range(81)), list(range(27, 108))]


@pytest.mark.parametrize("stride", [0, -1])
def test_invalid_evaluation_stride_is_rejected(tmp_path, stride):
    with pytest.raises(ValueError, match="must be positive"):
        DynamicMotionDataset3D(trial(tmp_path, 130, stride=stride), split="test")
