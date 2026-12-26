"""Visual guards for returning a mispicked cube in this calibrated tabletop scene."""

import cv2
import numpy as np

from control.vision import DetectionError, HUES

COLORS = ("red", "green", "blue")
RELEASE_Z = 0.0205
RETURN_TOLERANCE = 0.008


def check_color(rgb, color):
    """A veto only: do not substitute a color if the VLM misreads the gap."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in HUES[color]:
        mask |= cv2.inRange(hsv, (lo, 95, 35), (hi, 255, 255))
    if cv2.countNonZero(mask) < 0.70 * mask.size:
        raise DetectionError(f"RGB crop does not confirm VLM color {color}")


def check_source(frame, xy):
    """Check a 64 mm square for visible obstructions before vertical descent."""
    offsets = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * 0.032
    polygon = np.rint(frame.project(np.column_stack((xy + offsets, np.zeros(4))))).astype(np.int32)
    h, w = frame.rgb.shape[:2]
    if np.any(polygon < 0) or np.any(polygon >= [w, h]):
        raise DetectionError("Return footprint is outside the global view")
    mask = cv2.fillConvexPoly(np.zeros((h, w), np.uint8), polygon, 255)
    pixels = cv2.cvtColor(frame.rgb, cv2.COLOR_RGB2HSV)[mask > 0]
    # The tan tabletop has low saturation, including in the shadow of the hand.
    visible = (pixels[:, 1] < 55) & (pixels[:, 2] > 90) & (pixels[:, 2] < 235)
    if len(pixels) < 100 or visible.mean() < 0.98:
        raise DetectionError("Return footprint obstructed or uncertain")
    return float(visible.mean())


def check_release(tcp, source):
    if np.linalg.norm(tcp[:2] - source) > 0.003 or abs(tcp[2] - RELEASE_Z) > 0.0015:
        raise DetectionError("Gripper not settled at the original tabletop position")
