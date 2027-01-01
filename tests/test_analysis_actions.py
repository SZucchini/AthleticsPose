import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from scripts.analyze_predictions import find_prediction_files


class AnalysisActionsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.original = ["hurdle", "sd", "sprint", "racewalk", "running"]
        self.extra = ["discus", "shotput"]
        for action in self.original + self.extra:
            subject = self.root / action / "S00"
            subject.mkdir(parents=True)
            (subject / "20250125_00_1.npy").touch()
        (self.root / "discus/S00/20250125_01_2.npy").touch()
        (self.root / "notes").mkdir()
        (self.root / "notes/readme.txt").touch()

    def test_default_keeps_original_actions_and_reports_exclusions(self):
        with redirect_stdout(io.StringIO()) as log:
            files = find_prediction_files(self.root)
        self.assertEqual([action for _, action, _ in files], self.original)
        self.assertIn("Excluded discus predictions: 2", log.getvalue())
        self.assertIn("Excluded shotput predictions: 1", log.getvalue())
        self.assertIn("--all-actions", log.getvalue())

    def test_all_actions_preserve_subjects_and_trials(self):
        files = find_prediction_files(self.root, all_actions=True)
        self.assertEqual(len(files), 8)
        self.assertEqual({path for path, _, _ in files}, set(self.root.glob("*/*/*.npy")))
        for path, action, subject in files:
            self.assertEqual((action, subject), (path.parent.parent.name, "S00"))
