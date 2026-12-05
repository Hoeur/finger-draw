"""Single-hand gesture classification with hysteresis, plus a synthetic hand generator for tests/previews.

Landmarks are 21 MediaPipe hand points converted to pixel space: (x*w, y*h, z*w).
All thresholds are relative to hand size (wrist -> middle-finger MCP), so they work at any distance.
"""
from __future__ import annotations

import math

import numpy as np

from filters import PointFilter

WRIST, THUMB_TIP, INDEX_MCP, INDEX_TIP, MIDDLE_MCP, PINKY_MCP = 0, 4, 5, 8, 9, 17
TIPS = (8, 12, 16, 20)
PIPS = (6, 10, 14, 18)
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11), (11, 12),
         (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17), (17, 18), (18, 19), (19, 20)]

EXTENDED = 1.2      # wrist->tip / wrist->pip above this = finger straight
FOLDED = 1.0        # below this = finger curled into palm
PINCH_ON, PINCH_OFF = 0.26, 0.40   # thumb-index distance / hand size (hysteresis band)
THUMB_OUT = 0.55    # thumb tip -> index MCP / hand size above this = thumb extended

GESTURES = ("none", "point", "two", "pinch", "palm", "fist", "other")
# consecutive detections required before switching to a gesture (debounce)
FRAMES_NEEDED = {"point": 3, "two": 3, "pinch": 2, "palm": 4, "fist": 4, "other": 4, "none": 1}


def _d(p, a, b) -> float:
    return float(np.linalg.norm(p[a] - p[b]))


def hand_size(p) -> float:
    return max(_d(p, WRIST, MIDDLE_MCP), 1e-3)


def features(p: np.ndarray) -> dict:
    size = hand_size(p)
    ratios = [_d(p, WRIST, t) / max(_d(p, WRIST, q), 1e-3) for t, q in zip(TIPS, PIPS)]
    return {
        "size": size,
        "ratios": ratios,                                   # index, middle, ring, pinky
        "thumb": _d(p, THUMB_TIP, INDEX_MCP) / size,
        "pinch": _d(p, THUMB_TIP, INDEX_TIP) / size,
    }


def classify(p: np.ndarray, was_pinching: bool = False) -> str:
    """Raw per-frame gesture. `was_pinching` enables pinch hysteresis."""
    f = features(p)
    r = f["ratios"]
    ext = [x > EXTENDED for x in r]
    folded = [x < FOLDED for x in r]
    thr = PINCH_OFF if was_pinching else PINCH_ON
    # pinch first, but only if the index isn't curled into the palm (that's a fist)
    if f["pinch"] < thr and r[0] > 0.95:
        return "pinch"
    if all(folded):
        return "fist"
    if all(ext) and f["thumb"] > THUMB_OUT:
        return "palm"
    if ext[0] and ext[1] and not ext[2] and not ext[3]:
        return "two"
    if ext[0] and not ext[1] and not ext[2] and not ext[3]:
        return "point"
    return "other"


class Stabilizer:
    """Debounce: a new gesture must be seen for N consecutive frames before it becomes the stable one."""

    def __init__(self):
        self.stable = "none"
        self.cand = None
        self.count = 0

    def update(self, raw: str) -> str:
        if raw == self.stable:
            self.cand, self.count = None, 0
            return self.stable
        if raw == self.cand:
            self.count += 1
        else:
            self.cand, self.count = raw, 1
        if self.count >= FRAMES_NEEDED.get(raw, 3):
            self.stable, self.cand, self.count = raw, None, 0
        return self.stable


class HandState:
    """Per-hand tracking state: debounced gesture + One-Euro-filtered cursor points."""

    def __init__(self, label: str):
        self.label = label
        self.stab = Stabilizer()
        self.raw = "none"
        self.gesture = "none"
        self.pinching = False
        self.tip_f = PointFilter(1.2, 0.012)
        self.pinch_f = PointFilter(1.0, 0.01)
        self.tip = None
        self.pinch_pt = None
        self.pts = None
        self.last_seen = 0.0

    def update(self, pts: np.ndarray, now: float):
        self.pts = pts
        self.last_seen = now
        self.raw = classify(pts, self.pinching)
        self.pinching = self.raw == "pinch"
        self.gesture = self.stab.update(self.raw)
        self.tip = self.tip_f(pts[INDEX_TIP], now)
        mid = (pts[THUMB_TIP][:2] + pts[INDEX_TIP][:2]) / 2
        self.pinch_pt = self.pinch_f(mid, now)

    @property
    def palm_center(self):
        return tuple(((self.pts[0][:2] + self.pts[9][:2]) / 2).tolist())


# ------------------------------------------------------------------------------------------
# Synthetic hands (tests + offline HUD preview)
# ------------------------------------------------------------------------------------------
def synthetic_hand(kind: str, cx: float, cy: float, s: float = 120.0, angle_deg: float = 0.0) -> np.ndarray:
    """Build 21 pixel-space landmarks (x, y, z) for kind in point/two/pinch/palm/fist.

    (cx, cy) is the middle-finger MCP, s is the hand size (wrist -> middle MCP), fingers point up.
    """
    p = np.zeros((21, 3), np.float32)
    p[0] = (0, s, 0)
    mcps = {5: (-0.30, 0.0), 9: (0.0, 0.0), 13: (0.27, 0.03), 17: (0.50, 0.12)}
    length = {5: 0.95, 9: 1.05, 13: 0.95, 17: 0.75}
    ext_fingers = {"point": {5}, "two": {5, 9}, "palm": {5, 9, 13, 17}, "fist": set(), "pinch": set()}[kind]
    for m, (mx, my) in mcps.items():
        base = np.array([mx * s, my * s, 0])
        L = length[m]
        p[m] = base
        if m in ext_fingers:
            p[m + 1] = base + (0, -0.45 * s * L, 0)
            p[m + 2] = base + (0, -0.72 * s * L, 0)
            p[m + 3] = base + (0, -0.95 * s * L, 0)
        elif kind == "pinch" and m == 5:
            p[m + 1] = base + (0, -0.42 * s, 0)
            p[m + 2] = base + (-0.10 * s, -0.60 * s, 0)
            p[m + 3] = base + (-0.20 * s, -0.68 * s, 0)
        else:  # curled into the palm
            p[m + 1] = base + (0, -0.35 * s, -0.1 * s)
            p[m + 2] = base + (0, -0.25 * s, -0.25 * s)
            p[m + 3] = base + (0, 0.05 * s, -0.15 * s)
    p[1] = (-0.25 * s, 0.8 * s, 0)
    p[2] = (-0.50 * s, 0.55 * s, 0)
    if kind == "pinch":
        tip = p[8] + (0.04 * s, 0.03 * s, 0)
        p[3] = (p[2] + tip) / 2 + (-0.08 * s, 0, 0)
        p[4] = tip
    elif kind == "palm":
        p[3], p[4] = (-0.75 * s, 0.30 * s, 0), (-0.95 * s, 0.02 * s, 0)
    else:  # tucked
        p[3], p[4] = (-0.40 * s, 0.38 * s, 0), (-0.15 * s, 0.35 * s, 0)
    a = math.radians(angle_deg)
    rot = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]], np.float32)
    p = p @ rot.T
    p[:, 0] += cx
    p[:, 1] += cy
    return p
