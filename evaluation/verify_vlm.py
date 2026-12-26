"""Offline cross-check of VLM traces, saved image pairs and independent contact logs."""

import argparse
import json
from math import dist
from pathlib import Path


def verify_return(row, checks, color, report, errors):
    """Identify the first mispick by contact before reading any model decision."""
    report["wrong_first_grasps"] += 1
    steps = row["steps"]
    first = {s["stage"]: (i, s) for i, s in enumerate(steps) if s.get("attempt") == 1}
    if "lift" not in first:
        return
    i, lift = first["lift"]
    cube = lift["cubes"][color]
    if not (all(cube["fingers"]) and "surface" not in cube["contacts"] and lift["tcp_m"][2] > 0.12):
        return
    report["wrong_lifts"] += 1
    if (
        checks[i]["response"].strip(" .!\n`*").lower() != color
        or lift["held_color"] != color
        or lift["vlm"] != "WRONG"
    ):
        return
    report["identified_wrong_lifts"] += 1
    order = ["lift", "return_lower", "return_release", "return_raise", "home"]
    if any(stage not in first for stage in order) or "transfer" in first:
        return
    indices = [first[stage][0] for stage in order]
    if indices != sorted(indices):
        return
    lower, release, raised = [first[name][1] for name in order[1:4]]
    if (
        not all(lower["cubes"][color]["fingers"])
        or lower["held_color"] != color
        or abs(release["tcp_m"][2] - 0.0205) > 0.0015
        or release["gripper_m"] < 0.07
        or raised["vlm"] != "RETURNED"
    ):
        return
    for s in steps[indices[2] :]:
        obj = s["cubes"][color]
        if "surface" not in obj["contacts"] or any(obj["fingers"]) or "tray_floor" in obj["contacts"]:
            return
    vision = row["vision"]
    source = vision["overview"]["objects"][color]["xy_m"]
    restored = vision["restored_1"]["objects"][color]["xy_m"]
    mm = dist(source, restored) * 1000
    if mm > 8 or dist(release["tcp_m"][:2], source) > 0.003:
        return
    report["verified_returns"] += 1
    errors.append(mm)
    target = row["target"]
    if not all(
        target in vision.get(view, {}).get("objects", {}) for view in ("overview_1", "alignment_1")
    ):
        return
    report["relocalized_after_return"] += 1
    second = {s["stage"]: s for s in steps if s.get("attempt") == 2}
    if not all(k in second and all(second[k]["fingers"]) for k in ("grasp", "lift", "transfer")):
        return
    if second["lift"]["held_color"] != target or "surface" in second["lift"]["contacts"]:
        return
    report["correct_regrasps_after_return"] += 1
    report["final_placements_after_return"] += row["success"] and "tray_floor" in steps[-1]["contacts"]


def audit(folder, *, check_images=True):
    rows = [json.loads(line) for line in (folder / "episodes.jsonl").read_text().splitlines()]
    if not rows:
        raise ValueError(f"No episodes in {folder}")
    report = dict(
        image_files_checked=check_images,
        episodes=len(rows),
        successes=0,
        steps=0,
        checks=0,
        reviews=0,
        empty_first_grasps=0,
        retry_after_miss=0,
        successful_regrasps=0,
        final_placements_after_miss=0,
        wrong_first_grasps=0,
        wrong_lifts=0,
        identified_wrong_lifts=0,
        verified_returns=0,
        relocalized_after_return=0,
        correct_regrasps_after_return=0,
        final_placements_after_return=0,
        retries_without_initial_miss=0,
        failed=[],
    )
    errors = []
    for row in rows:
        steps = row["steps"]
        trace = folder / row["vlm"]["trace"]
        events = [json.loads(line) for line in trace.read_text().splitlines()]
        checks = [e for e in events if e["stage"] != "plan" and not e["stage"].endswith("_review")]
        reviews = [e for e in events if e["stage"].endswith("_review")]
        if len(reviews) != row["vlm"].get("reviews", 0):
            raise ValueError(f"Unmatched review in {trace}")
        report["reviews"] += len(reviews)
        if len(checks) != len(steps) or len(checks) != row["vlm"]["checks"]:
            raise ValueError(f"Missing check in {trace}")
        for i, (obs, step) in enumerate(zip(checks, steps), 1):
            if obs["step"] != i or obs["stage"] != step["stage"] or not obs["response"]:
                raise ValueError(f"Unmatched decision at {trace}, step {i}")
        for event in events:
            files = event["images"]
            if (
                len(files) < 2
                or not files[0].endswith("_global.png")
                or not files[1].endswith("_wrist.png")
            ):
                raise ValueError(f"Missing camera pair in {trace}")
            if check_images:
                for name in files:
                    if not (trace.parent / name).stat().st_size:
                        raise ValueError(f"Empty image {name}")
        report["steps"] += len(steps)
        report["checks"] += len(checks)
        report["successes"] += row["success"]
        grasps = [s for s in steps if s["stage"] == "grasp"]
        cubes = grasps[0].get("cubes", {}) if grasps else {}
        other = [c for c, obj in cubes.items() if c != row["target"] and all(obj["fingers"])]
        missed = (
            grasps
            and not any(grasps[0]["fingers"])
            and "surface" in grasps[0]["contacts"]
            and not any(any(obj["fingers"]) for obj in cubes.values())
        )
        if other:
            verify_return(row, checks, other[0], report, errors)
        elif missed:
            report["empty_first_grasps"] += 1
            retry = any(s.get("vlm") == "RETRY" for s in steps)
            report["retry_after_miss"] += retry
            recovered = retry and any(all(s["fingers"]) for s in grasps[1:]) and row["lifted"]
            report["successful_regrasps"] += recovered
            report["final_placements_after_miss"] += recovered and row["success"]
        elif row["vlm"]["retries"]:
            report["retries_without_initial_miss"] += 1
        if not row["success"]:
            report["failed"].append(dict(episode=row["episode"], error=row["error"]))
    if errors:
        report["mean_visual_return_error_mm"] = round(sum(errors) / len(errors), 3)
        report["max_visual_return_error_mm"] = round(max(errors), 3)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument(
        "--logs-only", action="store_true",
        help="Check logged camera names, actions and contacts without opening the image files.",
    )
    args = parser.parse_args()
    reports = {p.name: audit(p, check_images=not args.logs_only) for p in args.folders}
    print(json.dumps(reports, indent=2))
