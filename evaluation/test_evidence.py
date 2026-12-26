"""Checks for the archived real-model runs. No rendering or model required."""

import json
from pathlib import Path
import unittest

from evaluation.verify_vlm import audit


VLM = Path(__file__).resolve().parents[1] / "evidence/vlm"


class EvidenceTests(unittest.TestCase):
    def test_demo_images(self):
        for name in ("demo", "putback_demo"):
            with self.subTest(name=name):
                result = audit(VLM / name)
                self.assertTrue(result["image_files_checked"])
                self.assertEqual(result["successes"], 1)

    def test_batch_logs(self):
        for name, metric in (("verified", "final_placements_after_miss"),
                             ("putback", "final_placements_after_return")):
            with self.subTest(name=name):
                folder = VLM / name
                result = audit(folder, check_images=False)
                summary = json.loads((folder / "summary.json").read_text())
                self.assertFalse(result["image_files_checked"])
                self.assertEqual(result["episodes"], 15)
                self.assertEqual(result["checks"], result["steps"])
                self.assertEqual(result["successes"], summary["successes"])
                self.assertEqual(result[metric], 15)

    def test_missing_frames_fail_by_default(self):
        with self.assertRaises(FileNotFoundError):
            audit(VLM / "verified")


if __name__ == "__main__":
    unittest.main()
