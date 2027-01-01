import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scripts.analyze_predictions import aggregate_results, save_results


class PredictionReportTest(unittest.TestCase):
    def test_float32_metrics_can_be_saved(self):
        trial = {
            "action": "hurdle",
            "camera_view": "side",
            "mpjpe_per_frame": np.array([2, 6], dtype=np.float32),
            "p_mpjpe_per_frame": np.array([1, 3], dtype=np.float32),
            "scale_classes": np.array([0, 2]),
        }
        report = {
            "directory": "pred_from_gt",
            "total_files": 1,
            "processed_files": 1,
            "results": aggregate_results([trial]),
        }

        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            save_results(report, output)
            saved = json.loads((output / "pred_from_gt_results.json").read_text())["results"]
            self.assertEqual(saved["overall"], {"mpjpe": 4.0, "p_mpjpe": 2.0, "count": 2})
            self.assertEqual(saved["by_action_scale"]["hurdle_small"]["mpjpe"], 2.0)
            self.assertTrue((output / "pred_from_gt_results.txt").is_file())
            self.assertTrue((output / "pred_from_gt_results.csv").is_file())
