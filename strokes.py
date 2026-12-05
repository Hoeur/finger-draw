"""Vector stroke model: point lists with undo/redo, transforms and shape snapping."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Stroke:
    pts: np.ndarray          # (N, 2) float32. For kind == "ring": [center, point-on-circle]
    color: str
    thickness: float
    kind: str = "free"       # free | line | ring

    def copy(self) -> "Stroke":
        return Stroke(self.pts.copy(), self.color, self.thickness, self.kind)

    @property
    def center(self) -> np.ndarray:
        return self.pts[0] if self.kind == "ring" else self.pts.mean(axis=0)

    @property
    def radius(self) -> float:
        return float(np.linalg.norm(self.pts[1] - self.pts[0])) if self.kind == "ring" else 0.0

    def distance(self, p) -> float:
        p = np.asarray(p, np.float32)
        if self.kind == "ring":
            return abs(float(np.linalg.norm(p - self.pts[0])) - self.radius)
        if len(self.pts) == 1:
            return float(np.linalg.norm(p - self.pts[0]))
        a, b = self.pts[:-1], self.pts[1:]
        ab = b - a
        denom = np.maximum((ab * ab).sum(1), 1e-6)
        t = np.clip(((p - a) * ab).sum(1) / denom, 0, 1)
        proj = a + ab * t[:, None]
        return float(np.sqrt(((proj - p) ** 2).sum(1)).min())


def transform_stroke(s: Stroke, c0, c1, scale: float = 1.0, angle: float = 0.0) -> Stroke:
    """p' = R(angle) * scale * (p - c0) + c1"""
    c0 = np.asarray(c0, np.float32)
    c1 = np.asarray(c1, np.float32)
    ca, sa = math.cos(angle) * scale, math.sin(angle) * scale
    m = np.array([[ca, -sa], [sa, ca]], np.float32)
    pts = (s.pts - c0) @ m.T + c1
    return Stroke(pts.astype(np.float32), s.color, float(np.clip(s.thickness * scale, 1, 60)), s.kind)


def path_length(pts: np.ndarray) -> float:
    if len(pts) < 2:
        return 0.0
    return float(np.sqrt((np.diff(pts, axis=0) ** 2).sum(1)).sum())


def fit_circle(pts: np.ndarray):
    """Algebraic (Kasa) least-squares circle fit -> (cx, cy, r)."""
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    a = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x * x + y * y
    (cx, cy, c), *_ = np.linalg.lstsq(a, b, rcond=None)
    r = math.sqrt(max(c + cx * cx + cy * cy, 0.0))
    return cx, cy, r


def snap_shape(pts: np.ndarray):
    """Return (kind, pts) if the freehand path is roughly a closed circle or a straight line, else None."""
    pts = np.asarray(pts, np.float32)
    if len(pts) < 6:
        return None
    length = path_length(pts)
    if length < 60:
        return None
    chord = float(np.linalg.norm(pts[-1] - pts[0]))
    # --- circle: closed path, points at near-constant distance from the fitted center, full sweep
    if chord < 0.22 * length:
        cx, cy, r = fit_circle(pts)
        if r > 18:
            d = np.sqrt(((pts - (cx, cy)) ** 2).sum(1))
            ang = np.unwrap(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
            sweep = abs(ang[-1] - ang[0])
            if d.std() / r < 0.16 and sweep > 1.65 * math.pi and 0.7 < length / (2 * math.pi * r) < 1.5:
                c = np.array([cx, cy], np.float32)
                return "ring", np.array([c, c + (r, 0)], np.float32)
    # --- line: endpoints far apart, every point close to the chord
    if chord > 0.85 * length and chord > 50:
        d = pts[-1] - pts[0]
        n = np.array([-d[1], d[0]], np.float32) / max(chord, 1e-6)
        dev = np.abs((pts - pts[0]) @ n).max()
        if dev < max(0.07 * chord, 6):
            return "line", np.array([pts[0], pts[-1]], np.float32)
    return None


class StrokeStore:
    """Committed strokes + the stroke currently being drawn, with snapshot-based undo/redo."""

    def __init__(self, max_history: int = 80):
        self.strokes: list[Stroke] = []
        self.undo_stack: list[list[Stroke]] = []
        self.redo_stack: list[list[Stroke]] = []
        self.max_history = max_history
        self.current: list[tuple[float, float]] | None = None
        self.current_style: tuple[str, float] | None = None
        self.version = 0

    # -- history ---------------------------------------------------------------------------
    def snapshot(self) -> list[Stroke]:
        return [s.copy() for s in self.strokes]

    def checkpoint(self, snap: list[Stroke] | None = None):
        self.undo_stack.append(self.snapshot() if snap is None else [x.copy() for x in snap])
        del self.undo_stack[:-self.max_history]
        self.redo_stack.clear()

    def _changed(self):
        self.version += 1

    def undo(self) -> bool:
        if not self.undo_stack:
            return False
        self.redo_stack.append(self.snapshot())
        self.strokes = self.undo_stack.pop()
        self._changed()
        return True

    def redo(self) -> bool:
        if not self.redo_stack:
            return False
        self.undo_stack.append(self.snapshot())
        self.strokes = self.redo_stack.pop()
        self._changed()
        return True

    def clear(self) -> list[Stroke]:
        old = self.strokes
        if old:
            self.checkpoint()
            self.strokes = []
            self._changed()
        return old

    # -- live drawing ----------------------------------------------------------------------
    def begin(self, p, color: str, thickness: float):
        self.current = [(float(p[0]), float(p[1]))]
        self.current_style = (color, float(thickness))

    def extend(self, p, min_dist: float = 2.0) -> bool:
        if self.current is None:
            return False
        lx, ly = self.current[-1]
        if math.hypot(p[0] - lx, p[1] - ly) < min_dist:
            return False
        self.current.append((float(p[0]), float(p[1])))
        return True

    def end(self, snap: bool = False) -> Stroke | None:
        if self.current is None:
            return None
        pts = np.array(self.current, np.float32)
        color, thick = self.current_style
        self.current = self.current_style = None
        if len(pts) == 1:
            pts = np.vstack([pts, pts + 0.5])
        kind = "free"
        if snap:
            res = snap_shape(pts)
            if res:
                kind, pts = res
        st = Stroke(pts, color, thick, kind)
        self.checkpoint()
        self.strokes.append(st)
        self._changed()
        return st

    def cancel(self):
        self.current = self.current_style = None

    # -- editing ---------------------------------------------------------------------------
    def nearest(self, p, max_dist: float) -> int | None:
        best, best_d = None, max_dist
        for i, s in enumerate(self.strokes):
            d = s.distance(p)
            if d <= best_d:
                best, best_d = i, d
        return best

    def apply_transform(self, base: list[Stroke], idx: int | None, c0, c1, scale=1.0, angle=0.0):
        """Set strokes = base with stroke `idx` (or all if None) transformed. Base-relative => no drift."""
        out = []
        for i, s in enumerate(base):
            out.append(transform_stroke(s, c0, c1, scale, angle) if idx is None or i == idx else s.copy())
        self.strokes = out
        self._changed()

    def bounds(self):
        if not self.strokes:
            return None
        allp = []
        for s in self.strokes:
            if s.kind == "ring":
                r = s.radius
                allp += [s.pts[0] - r, s.pts[0] + r]
            else:
                allp.append(s.pts.min(0))
                allp.append(s.pts.max(0))
        a = np.array(allp)
        return a.min(0), a.max(0)

    def __len__(self):
        return len(self.strokes)
