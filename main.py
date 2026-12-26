"""Run a single demonstration or a sequence of randomized physics checks."""

import argparse
from contextlib import nullcontext
from datetime import datetime
import json
import os
from pathlib import Path
import sys

if sys.platform.startswith("linux") and not os.getenv("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")

from control.closed_loop import ClosedLoop
from control.panda import Panda
from control.vlm import LocalVLM, ModelError
from env.cameras import Cameras
from evaluation.episode import run_episode
from env.tabletop import COLORS, Tabletop


def play(env, cameras, model, args, output, i, target):
    loop = None
    if model:
        Panda(env).hold(0.5)
        instruction = args.instruction or f"Pick up the {target} cube and put it in the orange tray."
        loop = ClosedLoop(
            cameras.capture,
            model,
            output / f"episode_{i+1:03}",
            instruction,
            args.max_retries,
            args.max_steps,
            args.miss_once,
            args.wrong_once,
        )
        try:
            loop.plan()
            if not args.instruction and loop.target != target:
                raise ModelError(f"Planned {loop.target} for requested {target}")
        except ModelError as exc:
            return dict(
                target=loop.target,
                success=False,
                score=0,
                steps=[],
                vlm=loop.metadata(),
                error=str(exc),
                perception="opencv_rgb",
                vision={},
                lifted=False,
            )
        target = loop.target
    recorder = nullcontext()
    if args.video and i == 0:
        from evaluation.record import Recorder

        recorder = Recorder(cameras, target, output)
    with recorder as rec:
        return run_episode(env, cameras, target, rec, loop)


def run(args):
    env = Tabletop()
    output = args.out or Path("runs") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True, exist_ok=False)
    print(f"Output: {output.resolve()}", flush=True)
    successes = score_sum = action_count = 0
    engine = LocalVLM() if args.vlm else nullcontext()
    with engine as model, Cameras(env) as cameras, (output / "episodes.jsonl").open(
        "w", encoding="utf-8"
    ) as log:
        if model:
            print("Offline model", model.info, flush=True)
        for i in range(args.episodes):
            seed = None if args.seed is None else args.seed + i
            env.reset(seed)
            target = list(COLORS)[i % len(COLORS)] if args.target == "cycle" else args.target
            result = play(env, cameras, model, args, output, i, target)
            target = result["target"] or "?"
            result.update(episode=i + 1, seed=seed)
            print(json.dumps(result, allow_nan=False), file=log, flush=True)
            successes += result["success"]
            score_sum += result["score"]
            action_count += sum(s["stage"] not in ("ready", "finish") for s in result["steps"])
            print(
                f'{i+1:02d}  seed={str(seed):>4}  {target:5}  score={result["score"]:3}'
                f'  {result["error"] or "OK"}',
                flush=True,
            )
    summary = dict(
        controller="vlm" if args.vlm else "script",
        perception="opencv_rgb",
        episodes=args.episodes,
        successes=successes,
        success_rate=successes / args.episodes,
        mean_score=score_sum / args.episodes,
        mean_actions=action_count / args.episodes,
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))
    return int(successes != args.episodes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vlm", action="store_true", help="Local multimodal planning and checks.")
    fault = parser.add_mutually_exclusive_group()
    fault.add_argument(
        "--wrong-once",
        choices=["auto", *COLORS],
        nargs="?",
        const="auto",
        help="Make the first pick target a distractor. Optional color. Enables VLM.",
    )
    fault.add_argument(
        "--miss-once", action="store_true", help="Apply +60 mm X on first grasp only. Enables VLM."
    )
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-steps", type=int, default=24)
    goal = parser.add_mutually_exclusive_group()
    goal.add_argument("--instruction", help="Single natural language pick-and-place task. Enables VLM.")
    goal.add_argument(
        "--target",
        choices=[*COLORS, "cycle"],
        default="red",
        help="Choose a cube, or rotate through red, green and blue.",
    )
    parser.add_argument("--seed", type=int, help="Randomize cube locations, increment per episode.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument(
        "--video", action="store_true", help="Save dual-camera MP4 and PNGs for episode 1."
    )
    parser.add_argument(
        "--out", type=Path, help="New output directory, defaults to a timestamp in runs/."
    )
    args = parser.parse_args()
    args.vlm = bool(args.vlm or args.miss_once or args.wrong_once or args.instruction is not None)
    if args.instruction is not None and not args.instruction.strip():
        parser.error("Provide a non-empty instruction.")
    if args.max_steps < 1 or args.max_retries < 0:
        parser.error("Use positive steps and nonnegative retries.")
    if args.wrong_once in COLORS and not args.instruction and args.target in (args.wrong_once, "cycle"):
        parser.error("Choose a different distractor, or use --wrong-once without a color for cycle.")
    if args.episodes < 1 or (args.seed is not None and args.seed < 0):
        parser.error("Use a positive episode count and a nonnegative seed.")
    if args.episodes > 1 and args.seed is None:
        args.seed = 0
    if args.out and args.out.exists():
        parser.error("Output directory exists. Use a new path to preserve previous runs.")
    sys.exit(run(args))
