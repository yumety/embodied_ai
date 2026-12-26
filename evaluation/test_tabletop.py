import json
import os
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import numpy as np

from control.closed_loop import ClosedLoop
from control.panda import Panda
from env.cameras import Cameras
from env.tabletop import Tabletop, layout
from evaluation.episode import run_episode
from evaluation.verify_vlm import audit


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = Tabletop()
        cls.cameras = Cameras(cls.env)

    @classmethod
    def tearDownClass(cls):
        cls.cameras.renderer.close()

    def test_layout(self):
        np.testing.assert_array_equal(layout(42), layout(42))
        for seed in range(100):
            points = layout(seed)
            for i, p in enumerate(points):
                for q in points[:i]:
                    self.assertGreater(np.linalg.norm(p - q), 0.12)
            self.assertLess(points[:, 1].max(), 0.06)

    def test_pick_place(self):
        for seed, target in [(None, "red"), (1, "green"), (5, "blue")]:
            with self.subTest(seed=seed, target=target):
                self.env.reset(seed)
                result = run_episode(self.env, self.cameras, target)
                self.assertTrue(result["success"], result)
                self.assertIn("tray_floor", self.env.contacts(target))
                self.assertFalse(any(self.env.fingers(target)))
                stages = {s["stage"]: s for s in result["steps"]}
                # Compare commanded endpoints with independently saved detections.
                for stage, view, obj in [
                    ("approach", "overview", target),
                    ("descend", "alignment", target),
                    ("transfer", "overview", "tray"),
                ]:
                    seen = result["vision"][view]["objects"][obj]["xy_m"]
                    np.testing.assert_allclose(stages[stage]["tcp_m"][:2], seen, atol=0.0001)

    def test_unexpected_pick_and_return(self):
        for retries in (0, 1):
            with self.subTest(retries=retries), TemporaryDirectory() as directory:
                self.env.reset(None)
                Panda(self.env).hold(0.5)
                model = MagicMock()
                model.info = {"model": "test"}
                model.ask.side_effect = [
                    '{"target":"blue","destination":"tray","steps":["approach","grasp","lift","transfer","place"]}',
                    "ALIGNED",
                    "DOWN",
                    "RETRY",
                    "RED",
                    "RED",
                    "OPEN",
                    "RED",
                    "blue, green, red",
                    "ALIGNED",
                    "DOWN",
                    "HOLD",
                    "BLUE",
                    "BLUE",
                    "BLUE",
                    "OPEN",
                    "DONE",
                ]
                loop = ClosedLoop(
                    self.cameras.capture,
                    model,
                    Path(directory) / "trial",
                    "Pick the blue cube",
                    retries,
                    24,
                    False,
                )
                loop.plan()
                # Simulate a selection fault outside the controller. No --wrong-once flag.
                localize = loop.localize
                loop.localize = lambda suffix, _: localize(suffix, None if suffix else "red")
                result = run_episode(self.env, self.cameras, "blue", loop=loop)
                self.assertEqual(result["steps"][2]["vlm"], "VERIFY")
                self.assertEqual(result["steps"][3]["vlm"], "WRONG")
                self.assertTrue(loop.returns[0]["verified"])
                self.assertTrue(loop.returns[0]["on_table_at_end"])
                self.assertLess(loop.returns[0]["error_mm"], 8)
                self.assertEqual(
                    [s["stage"] for s in result["steps"][4:8]],
                    ["return_lower", "return_release", "return_raise", "home"],
                )
                result["episode"] = 1
                (Path(directory) / "episodes.jsonl").write_text(json.dumps(result) + "\n")
                report = audit(Path(directory))
                self.assertEqual(report["empty_first_grasps"], 0)
                self.assertEqual(report["verified_returns"], 1)
                self.assertEqual(report["final_placements_after_return"], retries)
                if retries:
                    self.assertTrue(result["success"], result["error"])
                    self.assertIn("tray_floor", self.env.contacts("blue"))
                    self.assertIn("overview_1", result["vision"])
                    self.assertIn("alignment_1", result["vision"])
                else:
                    self.assertIn("retry limit", result["error"])
                    self.assertEqual(len(result["steps"]), 8)

    def test_moved_tray(self):
        # Move the fixture in a separate scene. Only the camera sees its new pose.
        env = Tabletop()
        env.model.body("tray").pos[:2] = [0.52, 0.29]
        env.reset(7)
        with Cameras(env) as cameras:
            result = run_episode(env, cameras, "green")
        self.assertTrue(result["success"], result)
        estimate = result["vision"]["overview"]["objects"]["tray"]["xy_m"]
        np.testing.assert_allclose(estimate, [0.52, 0.29], atol=0.002)
        self.assertLess(
            np.linalg.norm(np.subtract(result["steps"][-1]["tcp_m"][:2], [0.52, 0.29])), 0.002
        )

    def test_no_fallback(self):
        original = self.cameras.capture
        for blocked, last in [("global", "ready"), ("wrist", "approach")]:
            with self.subTest(camera=blocked):
                self.env.reset(5)

                def masked(name):
                    frame = original(name)
                    if name == blocked:
                        return replace(frame, rgb=np.zeros_like(frame.rgb))
                    return frame

                with patch.object(self.cameras, "capture", masked):
                    result = run_episode(self.env, self.cameras, "blue")
                self.assertIn("found 0", result["error"])
                self.assertFalse(result["success"])
                self.assertEqual(result["steps"][-1]["stage"], last)
                self.assertGreater(result["steps"][-1]["gripper_m"], 0.075)


if __name__ == "__main__":
    unittest.main()
