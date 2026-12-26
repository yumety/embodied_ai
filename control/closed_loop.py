"""VLM skill planning and per-action RGB checks without object coordinates or contacts."""

import json
import re

import numpy as np

from control.putback import COLORS, RELEASE_Z, RETURN_TOLERANCE, check_color, check_release, check_source
from control.vision import DetectionError
from control.task import VisualPlan
from control.vlm import ModelError, Trace

PLANNER = (
    "You plan Panda arm motions for a single cube-to-tray request. Use the command and the two "
    "camera views. Reply JSON only with keys target (red, green or blue), destination (tray), "
    "steps (ordered list of skill names). For an unsupported task return "
    '{"error":"unsupported"}. Choose a physically valid order using these five skills, each '
    "once. Skills in arbitrary order: place (lower held cube into tray, release and withdraw), "
    "lift (raise a grasped cube), approach (hover over target cube), transfer (carry lifted cube "
    "to tray), grasp (descend on cube and close fingers)."
)
GRASP_CHECK = (
    "Image 1 is the robot scene. Image 2 is its wrist camera. Image 3 is the gap between the "
    "fingertips. Inspect ONLY the center of image 3. If a solid colored block (red, green or blue) "
    "fills the center, reply HOLD. If gray, shadow or empty space fills the center reply RETRY. "
    "One word only."
)
COLOR_CHECK = (
    "Image 1 is the robot scene. Image 2 is its wrist camera. Image 3 is a close-up between the "
    "two fingertips. Look ONLY at the CENTER of image 3. What single solid cube color fills that "
    "space? Answer RED, GREEN or BLUE for a solid colored cube. Answer EMPTY if the center shows "
    "gray, beige table or empty space. Ignore all distant cubes. Reply with one word."
)
CARRY = {"lift", "transfer", "lower"}
RETURN_CARRY = {"return_clear", "return_above", "return_lower"}

# Skills decompose further into guarded actuator commands. Each one gets a check.
SKILLS = {
    "place": ("lower", "release", "retreat"),
    "lift": ("lift",),
    "transfer": ("transfer",),
    "grasp": ("descend", "grasp"),
    "approach": ("approach",),
}
REQUIRES = {"grasp": "approach", "lift": "grasp", "transfer": "lift", "place": "transfer"}
CHECKS = {
    "approach": (
        "ALIGNED",
        "Is a colored block visible near the horizontal center of the wrist view below the hovering hand?",
    ),
    "descend": ("DOWN", "Has the open gripper moved down close to the tabletop for the grasp?"),
    "retreat": (
        "DONE",
        "Is the {target} block inside the orange tray with the open robot hand raised above it?",
    ),
}


def parse_plan(raw):
    try:
        payload = json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", raw))
        target, steps = payload["target"], payload["steps"]
        if target not in ("red", "green", "blue") or payload["destination"] != "tray":
            raise ValueError
        if not isinstance(steps, list) or len(steps) != len(SKILLS) or set(steps) != set(SKILLS):
            raise ValueError
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelError("Expected one supported cube, tray and five distinct skills") from exc
    for action, before in REQUIRES.items():
        if steps.index(before) > steps.index(action):
            raise ModelError(f"{before} must precede {action}")
    return target, steps


class ClosedLoop(VisualPlan):
    def __init__(
        self, capture, model, directory, instruction, retries, max_steps, miss_once, wrong_once=None
    ):
        self.trace = Trace(model, capture, directory)
        self.instruction = instruction
        self.retry_limit = retries
        self.max_steps = max_steps
        self.offset = 0.06 if miss_once else 0.0
        self.retries = self.count = 0
        self.verdict = None
        self.skills = []
        self.wrong_once = wrong_once
        self.held_color = None
        self.returns = []
        self.reviews = 0
        super().__init__(capture, None)

    def plan(self):
        prompt = PLANNER + "\nUser: " + self.instruction
        for attempt in range(2):
            raw = self.trace.query("plan", prompt, 0, limit=150)
            try:
                self.target, self.skills = parse_plan(raw)
            except ModelError as exc:
                if attempt or "unsupported" in raw:
                    raise
                prompt += f"\nYour previous plan {raw} was invalid: {exc}. Correct it."
            else:
                if self.wrong_once == self.target:
                    raise ModelError("Test distractor matches the requested target")
                return

    def _review_hover(self, expected):
        # At a 20 cm hover the camera is oblique: the cube is above the image centre.
        self.reviews += 1
        prompt = (
            "Report the dominant color of the THIRD image. One word only: RED, BLUE, GREEN or OTHER."
        )
        answer = self.trace.query("hover_review", prompt, self.count, detail="hover")
        color = answer.lower().strip(" .!\n`*")
        if color not in COLORS or color != expected:
            return False
        check_color(self.trace.crop, color)
        return True

    def check(self, stage, aperture):
        self.count += 1
        self.held_color = None
        gap = stage == "grasp"
        if stage in CARRY | RETURN_CARRY:
            # The VLM sees no requested color, selected candidate, or test flags.
            raw = self.trace.query(stage, COLOR_CHECK, self.count, detail="gap")
            color = raw.lower().strip(" .!\n`*")
            if color == "empty" and stage in CARRY and aperture < 0.025:
                self.verdict = "RETRY"
                return self.verdict
            if color not in COLORS or not 0.034 <= aperture <= 0.055:
                raise ModelError(f"Uncertain grasp: {raw}, opening {aperture:.4f} m")
            check_color(self.trace.crop, color)
            self.held_color = color
            if stage in RETURN_CARRY:
                if color != self.returns[-1]["color"]:
                    raise ModelError("Held color changed during return")
                self.verdict = "HOLD"
            else:
                self.verdict = "HOLD" if color == self.target else "WRONG"
            return self.verdict
        if gap:
            prompt = GRASP_CHECK
            valid = {"HOLD", "RETRY"}
        elif stage in ("reopen", "release", "return_release"):
            prompt = (
                "Image 1: scene. Image 2: wrist camera. Inspect whether the gripper has opened. "
                "The finger encoder measures {width} mm separation. Range is 0-80 mm. At 70 mm "
                "or wider the jaws are fully open. Reply OPEN if open, CLOSED otherwise. One "
                "word only."
            ).format(width=round(aperture * 1000))
            raw = self.trace.query(stage, prompt, self.count)
            decision = raw.strip().strip(".").upper()
            if decision not in ("OPEN", "CLOSED"):
                raise ModelError(f"Unexpected gripper response: {raw}")
            self.verdict = "OPEN" if decision == "OPEN" and aperture >= 0.07 else "STOP"
            return self.verdict
        elif stage == "return_raise":
            prompt = (
                "Image 2 is the wrist view after opening and lifting away. What color is the cube "
                "at the upper center of image 2 on the tabletop? Answer RED, BLUE, GREEN or EMPTY."
            )
            color = self.trace.query(stage, prompt, self.count).lower().strip(" .!")
            expected = self.returns[-1]["color"]
            self.verdict = "RETURNED" if color == expected or self._review_hover(expected) else "STOP"
            return self.verdict
        elif stage in ("backoff", "home"):
            # Before attempting another grasp, check that the target can be seen again.
            prompt = (
                "Look at the first image. Which colored blocks can you see on the table? List "
                "visible block colors only, separated by commas."
            )
            raw = self.trace.query(stage, prompt, self.count, limit=24)
            visible = self.target in re.findall(r"[a-z]+", raw.lower())
            self.verdict = "VISIBLE" if visible else "STOP"
            return self.verdict
        else:
            token, question = CHECKS[stage]
            prompt = (
                f"Image 1: robot scene. Image 2: wrist camera. Inspect the latest result "
                f"of {stage}. {question.format(target=self.target)} "
                f"Answer {token} if yes or STOP if no. One word only."
            )
            valid = {token, "STOP"}
        raw = self.trace.query(stage, prompt, self.count, detail="gap" if gap else None)
        decision = raw.upper().strip(" .!\n`*")
        if not gap:
            decision = {"YES": token, "NO": "STOP"}.get(decision, decision)
        if decision not in valid:
            raise ModelError(f"Unexpected {stage} response: {raw}")
        if stage == "grasp":
            # Never reopen on a visual miss while the fingers may be holding a cube.
            # VERIFY permits only the vertical lift, followed by a fresh identity check.
            if aperture < 0.025:
                decision = "RETRY"
            elif not 0.034 <= aperture <= 0.055:
                raise ModelError(f"Ambiguous grasp width {aperture:.4f} m")
            elif decision == "RETRY":
                decision = "VERIFY"
        if stage == "approach" and decision == "STOP":
            if self._review_hover(self.candidate):
                decision = "ALIGNED"
        if stage == "retreat" and decision == "STOP":
            # No further motion. Ask a separate, target-blind question once.
            self.reviews += 1
            prompt = (
                "Image 1: whole table. Image 2: wrist camera looking into an orange tray. "
                "Which cube is INSIDE the orange tray on the pale yellow floor? "
                "Ignore all cubes outside it. Answer with one word: red, green, blue or empty."
            )
            color = self.trace.query("tray_review", prompt, self.count).strip(" .!").lower()
            if color == self.target:
                decision = "DONE"
        self.verdict = decision
        return decision

    def guarded(self, command):
        if self.count >= self.max_steps:
            raise ModelError("Action limit reached")
        yield command
        if self.verdict == "STOP":
            raise ModelError(f"VLM stopped at {command[0]}: {self.verdict}")

    def _put_back(self, robot, home):
        color = self.held_color
        source = self.sources.get(color)
        # Use the pre-grasp camera observation keyed by the VLM answer, not the fault.
        if source is None or np.linalg.norm(source - self.xy) > 0.015:
            raise DetectionError("No consistent pre-grasp source for the held color")
        record = dict(color=color, source_m=source.tolist(), step=self.count, verified=False)
        self.returns.append(record)
        if robot.goal[2] < 0.19:
            yield from self.guarded(("return_clear", robot.move, [*robot.goal[:2], 0.20], 1.2))
        if np.linalg.norm(robot.goal[:2] - source) > 0.002:
            yield from self.guarded(("return_above", robot.move, [*source, 0.20], 1.8))
        record["clear_fraction"] = check_source(self.capture("global"), source)
        yield from self.guarded(("return_lower", robot.move, [*source, RELEASE_Z], 1.55))
        check_release(robot.env.tcp, source)
        yield from self.guarded(("return_release", robot.release))
        yield from self.guarded(("return_raise", robot.move, [*source, 0.20], 1.1))
        observed = self.observe(f"restored_{len(self.returns)}", "wrist", [color])
        if color not in observed:
            raise DetectionError("Released cube is missing from the return site")
        actual = observed[color]["xy_m"]
        record.update(restored_m=actual, error_mm=float(1000 * np.linalg.norm(source - actual)))
        if record["error_mm"] > 1000 * RETURN_TOLERANCE:
            raise DetectionError("Released cube outside return tolerance")
        record["verified"] = True
        yield from self.guarded(("home", robot.move, home, 1.5))

    def actions(self, robot):
        home = robot.goal.copy()
        stages = [stage for skill in self.skills for stage in SKILLS[skill]]
        while True:
            suffix = f"_{self.retries}" if self.retries else ""
            # Perturb only candidate selection on trial one. Recovery is independent of this flag.
            candidate = self.wrong_once if not self.retries else None
            if candidate == "auto":
                candidate = COLORS[(COLORS.index(self.target) + 1) % len(COLORS)]
            self.localize(suffix, candidate)
            for stage in stages:
                if stage == "descend":
                    self.align(suffix)
                    if self.offset and not self.retries:
                        self.xy[0] += self.offset
                yield from self.guarded(self.primitive(robot, stage))
                if self.verdict in ("WRONG", "RETRY"):
                    break
            else:
                return

            if self.verdict == "WRONG":
                # Return a held object even if the retry budget is exhausted.
                yield from self._put_back(robot, home)
            elif self.retries < self.retry_limit:
                yield from self.guarded(("reopen", robot.release))
                if robot.goal[2] < 0.19:
                    yield from self.guarded(("backoff", robot.move, [*robot.goal[:2], 0.20], 1.1))
                yield from self.guarded(("home", robot.move, home, 1.5))
            if self.retries >= self.retry_limit:
                raise ModelError("Grasp retry limit reached")
            self.retries += 1

    def metadata(self):
        return dict(
            instruction=self.instruction,
            model=self.trace.model.info,
            skills=self.skills,
            retries=self.retries,
            retry_limit=self.retry_limit,
            max_steps=self.max_steps,
            offset_m=self.offset,
            wrong_once=self.wrong_once,
            returns=self.returns,
            trace=self.trace.directory.name + "/trace.jsonl",
            checks=self.count,
            reviews=self.reviews,
        )
