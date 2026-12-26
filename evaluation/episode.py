"""Run the camera-driven plan and independently verify contacts and final RGB."""

import numpy as np

from control.panda import MotionError, Panda
from control.putback import COLORS
from control.task import VisualPlan
from control.vlm import ModelError
from control.vision import CUBE_SIZE, DetectionError, TRAY_BASE


def run_episode(env, cameras, target, recorder=None, loop=None):
    plan = loop or VisualPlan(cameras.capture, target)
    rows = []
    error = None
    inside = False

    def record_step(n):
        recorder.frame(env, stage, n)

    robot = Panda(env, record_step if recorder else None)
    try:
        if loop and recorder:
            recorder.show_plan(loop)
        for stage, execute, *args in plan.actions(robot):
            if recorder:
                recorder.save_detections(plan)
            motion_error = None
            try:
                execute(*args)
            except MotionError as exc:
                motion_error = exc
            finally:
                rows.append(
                    dict(
                        stage=stage,
                        time_s=round(env.data.time, 4),
                        tcp_m=env.tcp.tolist(),
                        fingers=env.fingers(target),
                        contacts=sorted(env.contacts(target)),
                        gripper_m=float(env.data.qpos[7] - env.data.qpos[8]),
                    )
                )
                if recorder:
                    recorder.snapshot(stage)
            if loop:
                # These contacts are recorded for the evaluator, never sent to the policy.
                rows[-1]["cubes"] = {
                    name: dict(fingers=env.fingers(name), contacts=sorted(env.contacts(name)))
                    for name in COLORS
                }
                decision = loop.check(stage, rows[-1]["gripper_m"])
                rows[-1].update(vlm=decision, attempt=loop.retries + 1, held_color=loop.held_color)
                if recorder:
                    recorder.show_check(loop, stage)
            if motion_error:
                raise motion_error
        # Check the released object from a fresh image at the tray floor height.
        final = plan.observe("placement", "wrist", [target], base=TRAY_BASE)
        tray_xy = plan.tray
        offset = np.subtract(final[target]["xy_m"], tray_xy)
        inside = bool(np.all(np.abs(offset) + CUBE_SIZE[0] / 2 < 0.100))
    except (DetectionError, MotionError, ModelError) as exc:
        error = str(exc)

    def held(phase):
        return any(
            s["stage"] == phase
            and all(s["fingers"])
            and s["tcp_m"][2] > 0.12
            and "surface" not in s["contacts"]
            for s in rows
        )

    lifted = held("lift")
    success = not error and lifted and held("transfer") and inside and env.released_on_floor(target)
    if loop:
        for record in loop.returns:
            color = record["color"]
            record["on_table_at_end"] = "surface" in env.contacts(color) and not any(env.fingers(color))
            success = success and record["verified"] and record["on_table_at_end"]
    if not success and error is None:
        error = "Failed grasp, transfer or final placement check"
    if recorder:
        recorder.save_detections(plan)
    result = dict(
        target=target,
        perception="opencv_rgb",
        vision=plan.views,
        steps=rows,
        lifted=lifted,
        success=success,
        error=error,
        score=100 if success else 50 if lifted else 0,
    )
    if loop:
        result["vlm"] = loop.metadata()
    return result
