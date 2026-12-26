"""Logic-only tests. Real inference runs are separate and preserve the RGB inputs."""

import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from control.closed_loop import ClosedLoop, ModelError, parse_plan
from control.putback import RELEASE_Z, check_color, check_release, check_source
from control.vision import DetectionError

PLAN = '{"target":"blue","destination":"tray","steps":["approach","grasp","lift","transfer","place"]}'

NORMAL = ["ALIGNED", "DOWN", "HOLD", "BLUE", "BLUE", "BLUE", "OPEN", "DONE"]


class LoopTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(parse_plan(PLAN)[0], "blue")
        for bad in (
            PLAN.replace("grasp", "invalid"),
            "{}",
            "move",
            PLAN.replace('"lift","transfer"', '"transfer","lift"'),
        ):
            with self.assertRaises(ModelError):
                parse_plan(bad)

    def simulate(self, replies, retries=1, limit=24):
        mock = MagicMock()
        mock.query.side_effect = [PLAN] + replies
        mock.crop = np.full((20, 20, 3), [0, 0, 255], dtype=np.uint8)
        with patch("control.closed_loop.Trace", return_value=mock):
            plan = ClosedLoop(None, None, None, "Pick the blue block", retries, limit, False)
        plan.localize, plan.align = MagicMock(), MagicMock()
        plan.candidate = "blue"
        plan.plan()
        robot = MagicMock()
        robot.goal = np.array([0.45, 0.0, 0.02])
        stages = []
        for stage, *_ in plan.actions(robot):
            stages.append(stage)
            width = 0.044 if stage in ("grasp", "lift", "transfer", "lower") else 0.078
            if stage == "grasp" and replies[len(stages) - 1] == "RETRY":
                width = 0.014
            plan.check(stage, width)
        self.assertEqual(plan.trace.query.call_count, len(stages) + 1 + plan.reviews)
        self.assertEqual(plan.localize.call_count, plan.retries + 1)
        self.assertEqual(plan.align.call_count, plan.retries + 1)
        return stages

    def test_no_spurious_retries(self):
        self.assertEqual(len(self.simulate(NORMAL)), 8)

    def test_model_triggers_recovery_without_injected_fault(self):
        checks = ["ALIGNED", "DOWN", "RETRY", "OPEN", "red, blue", "blue, green"]
        stages = self.simulate(checks + NORMAL)
        self.assertEqual(stages.count("grasp"), 2)
        self.assertEqual(stages[3:7], ["reopen", "backoff", "home", "approach"])

    def test_tray_review_cannot_accept_wrong_color(self):
        checks = NORMAL[:-1] + ["STOP"]
        with self.assertRaises(ModelError):
            self.simulate(checks + ["green"])
        self.assertEqual(len(self.simulate(checks + ["blue"])), 8)

    def test_ambiguous_return(self):
        frame = MagicMock()
        frame.project.return_value = [[5, 5], [25, 5], [25, 25], [5, 25]]
        frame.rgb = np.full((30, 30, 3), 180, dtype=np.uint8)
        xy = np.array([0.40, 0.0])
        self.assertEqual(check_source(frame, xy), 1.0)
        frame.rgb[10:18, 10:18] = [230, 4, 4]
        with self.assertRaises(DetectionError):
            check_source(frame, xy)
        with self.assertRaises(DetectionError):
            check_color(frame.rgb, "green")
        for tcp in ([0.40, 0.0, 0.2], [0.41, 0.0, RELEASE_Z]):
            with self.assertRaises(DetectionError):
                check_release(np.array(tcp), xy)

    def test_obstructed_source_prevents_descent_and_release(self):
        capture = MagicMock()
        frame = capture.return_value
        frame.project.return_value = [[5, 5], [25, 5], [25, 25], [5, 25]]
        frame.rgb = np.full((30, 30, 3), [0, 255, 0], dtype=np.uint8)
        with patch("control.closed_loop.Trace"):
            loop = ClosedLoop(capture, None, None, "Pick blue", 1, 24, False)
        robot = MagicMock()
        robot.goal = np.array([0.40, 0.0, 0.20])
        loop.held_color = "red"
        loop.xy = robot.goal[:2]
        loop.sources = {"red": loop.xy}
        with self.assertRaisesRegex(DetectionError, "obstructed"):
            next(loop._put_back(robot, robot.goal))
        self.assertFalse(loop.returns[0]["verified"])

    def test_unconfirmed_color_stops_before_transfer(self):
        with self.assertRaises(DetectionError):
            self.simulate(["ALIGNED", "DOWN", "HOLD", "RED"])
        with self.assertRaises(ModelError):
            self.simulate(["ALIGNED", "DOWN", "HOLD", "EMPTY"])

    def test_hover_review(self):
        with patch("control.closed_loop.Trace") as trace:
            loop = ClosedLoop(None, None, None, "Pick blue", 1, 24, False)
        loop.returns = [{"color": "red"}]
        trace.return_value.crop = np.full((20, 20, 3), [255, 0, 0], dtype=np.uint8)
        trace.return_value.query.side_effect = ["BLUE", "RED", "BLUE", "EMPTY"]
        self.assertEqual(loop.check("return_raise", 0.078), "RETURNED")
        self.assertEqual(loop.check("return_raise", 0.078), "STOP")

    def test_limits_and_invalid_decisions(self):
        for checks, retries, limit in [
            (["ALIGNED", "DOWN", "RETRY"], 0, 24),
            (["ALIGNED"], 1, 1),
            (["STOP", "EMPTY"], 1, 24),
            (["MAYBE"], 1, 24),
        ]:
            with self.assertRaises(ModelError):
                self.simulate(checks, retries, limit)


if __name__ == "__main__":
    unittest.main()
