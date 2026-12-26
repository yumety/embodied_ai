"""Offline audit only. This module is never imported by the controller or the runner."""
import argparse
import json
from pathlib import Path

import numpy as np

from env.tabletop import COLORS, layout


def audit(checks):
    errors = {"overview": [], "alignment": []}
    counts = {}
    for name in COLORS:
        rows = (checks / name / "episodes.jsonl").read_text().splitlines()
        successes = 0
        for line in rows:
            row = json.loads(line)
            if row["target"] != name or row["perception"] != "opencv_rgb":
                raise ValueError("Expected per-colour OpenCV run logs")
            successes += row["success"]
            # Recreate only the commanded initial layout for this offline comparison.
            reference = layout(row["seed"])[list(COLORS).index(name)]
            for phase in errors:
                observations = row["vision"].get(phase, {}).get("objects", {})
                if name in observations:
                    estimate = observations[name]["xy_m"]
                    errors[phase].append(1000 * np.linalg.norm(reference - estimate))
        counts[name] = dict(episodes=len(rows), successes=successes)
    report = {"counts": counts, "reference": "seeded initial XY, target cubes only"}
    for phase, values in errors.items():
        report[phase] = dict(detections=len(values),
                             mean_mm=float(np.mean(values)) if values else None,
                             max_mm=max(values, default=None))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checks", type=Path)
    print(json.dumps(audit(parser.parse_args().checks), indent=2))
