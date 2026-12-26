"""Visual pick-and-place. Inputs are RGB observations and robot primitives only."""

import numpy as np

from control.vision import DetectionError, HUES


class VisualPlan:
    def __init__(self, capture, target):
        self.capture = capture
        self.target = target
        self.views = {}
        self.frames = {}

    def observe(self, phase, camera, names, base=0.0):
        frame = self.capture(camera)
        self.frames[phase] = frame.rgb
        matches = {}
        self.views[phase] = dict(camera=camera, objects=matches)
        for name in names:
            try:
                matches[name] = frame.detect(name, base)
            except DetectionError as exc:
                # Distractors are useful for inspection but not required for motion.
                if name in (self.target, "tray"):
                    raise DetectionError(f"{phase}: {exc}") from exc
        return matches

    def localize(self, suffix="", candidate=None):
        scene = self.observe("overview" + suffix, "global", HUES)
        self.sources = {name: np.array(obj["xy_m"]) for name, obj in scene.items() if name != "tray"}
        self.candidate = candidate or self.target
        if self.candidate not in self.sources:
            raise DetectionError("No visible candidate for this attempt")
        self.coarse = self.sources[self.candidate].copy()
        self.tray = np.array(scene["tray"]["xy_m"])
        for point in (self.coarse, self.tray):
            if not (
                0.28 <= point[0] <= 0.62 and -0.30 <= point[1] <= 0.35 and np.linalg.norm(point) <= 0.67
            ):
                raise DetectionError("Estimated point outside Panda workspace")

    def align(self, suffix=""):
        close = self.observe("alignment" + suffix, "wrist", [self.candidate])
        if self.candidate not in close:
            raise DetectionError("Wrist camera cannot confirm pickup candidate")
        self.xy = np.array(close[self.candidate]["xy_m"])
        if np.linalg.norm(self.xy - self.coarse) > 0.015:
            raise DetectionError("Wrist and global estimates differ by more than 15 mm")

    def primitive(self, robot, stage):
        # Calls are lazy because the wrist frame is taken after approach.
        commands = {
            "approach": lambda: robot.move([*self.coarse, 0.20], 1.4),
            "descend": lambda: robot.move([*self.xy, 0.020], 1.1),
            "grasp": robot.grasp,
            "lift": lambda: robot.move([*self.xy, 0.20], 1.1),
            "transfer": lambda: robot.move([*self.tray, 0.20], 1.8),
            "lower": lambda: robot.move([*self.tray, 0.052], 0.95),
            "release": robot.release,
            "retreat": lambda: robot.move([*self.tray, 0.20], 1.0),
        }
        return stage, commands[stage]

    def actions(self, robot):
        yield "ready", robot.hold, 0.5
        self.localize()
        yield self.primitive(robot, "approach")
        self.align()
        for stage in ("descend", "grasp", "lift", "transfer", "lower", "release", "retreat"):
            yield self.primitive(robot, stage)
        yield "finish", robot.hold, 0.6
