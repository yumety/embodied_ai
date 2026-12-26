"""Colour and silhouette localization from a calibrated RGB frame, in metres."""
from dataclasses import dataclass
from itertools import product

import cv2
import numpy as np

# Hue in OpenCV's [0, 179]. The red band wraps around the hue circle.
HUES = {"red": [(0, 7), (172, 179)], "green": [(43, 90)],
        "blue": [(98, 136)], "tray": [(10, 28)]}
CUBE_SIZE = (.044, .044, .044)
TRAY_SIZE = (.220, .220, .066)
TRAY_BASE = .012
SIGNS = np.array(list(product((-1., 1.), repeat=3)))


class DetectionError(RuntimeError):
    """No unique, sufficiently visible object can be localized."""


def centroid(contour):
    m = cv2.moments(contour)
    return np.array([m["m10"], m["m01"]]) / m["m00"]


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    origin: np.ndarray
    rotation: np.ndarray  # optical camera frame (right, down, forward) to world
    fovy: float

    @property
    def principal(self):
        return (np.array(self.rgb.shape[1::-1]) - 1) / 2

    @property
    def focal(self):
        return self.rgb.shape[0] / (2 * np.tan(np.deg2rad(self.fovy) / 2))

    def intersect(self, uv, height):
        ray = self.rotation @ np.r_[(uv - self.principal) / self.focal, 1.]
        if ray[2] >= -1e-5 or height >= self.origin[2]:
            raise DetectionError("Pixel ray misses the horizontal plane")
        return (self.origin + ray * ((height - self.origin[2]) / ray[2]))[:2]

    def project(self, points):
        local = (points - self.origin) @ self.rotation
        if np.any(local[:, 2] <= 0):
            raise DetectionError("Object crosses the camera plane")
        return self.principal + self.focal * local[:, :2] / local[:, 2:]

    def fit(self, contour, size, base):
        # A slanted view includes side faces: its silhouette centroid is NOT the
        # projection of the 3-D centre. Iteratively remove that perspective offset.
        observed = centroid(contour)
        uv = observed.copy()
        z = base + size[2] / 2
        for _ in range(5):
            xy = self.intersect(uv, z)
            corners = np.r_[xy, z] + SIGNS * size / 2
            predicted = cv2.convexHull(self.project(corners).astype(np.float32))
            residual = observed - centroid(predicted)
            if np.linalg.norm(residual) < .01:
                break
            uv += residual
        # Compare the visible silhouette with the projection of the known shape.
        hull = cv2.convexHull(contour.astype(np.float32))
        common, _ = cv2.intersectConvexConvex(hull, predicted)
        union = cv2.contourArea(hull) + cv2.contourArea(predicted) - common
        iou = common / max(union, 1.)
        return dict(xy_m=xy.tolist(), center_px=uv.tolist(), iou=float(iou),
                    bbox_px=list(cv2.boundingRect(contour)))

    def detect(self, name, base=0.):
        hsv = cv2.cvtColor(self.rgb, cv2.COLOR_RGB2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in HUES[name]:
            mask |= cv2.inRange(hsv, (lo, 95, 35), (hi, 255, 255))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < 100 or area < .82 * cv2.contourArea(cv2.convexHull(contour)):
                continue
            x, y, w, h = cv2.boundingRect(contour)
            if min(x, y) < 1 or x + w >= mask.shape[1] or y + h >= mask.shape[0]:
                continue
            try:
                match = self.fit(contour, TRAY_SIZE if name == "tray" else CUBE_SIZE, base)
            except DetectionError:
                continue
            if match["iou"] >= .78:
                candidates.append(match)
        if len(candidates) != 1:
            raise DetectionError(f"{name}: expected one visible match, found {len(candidates)}")
        return candidates[0]
