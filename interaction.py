"""Camera-independent interaction logic: gestures -> drawing / grabbing / scaling / air-buttons.

`Interaction.update(observations, now)` is called once per hand-detection result. It is pure Python
(no OpenCV windows, no camera) so it can be unit-tested with synthetic landmarks.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import asdict, dataclass

import numpy as np

from gestures import HandState
from strokes import StrokeStore

# Neon palette (BGR)
PALETTE = {
    "cyan": (255, 230, 40),
    "blue": (255, 120, 30),
    "magenta": (255, 60, 235),
    "gold": (40, 170, 255),       # arc-reactor orange/gold
    "lime": (60, 255, 120),
    "red": (70, 50, 255),
    "white": (255, 250, 245),
}
ALIASES = {"green": "lime", "yellow": "gold", "orange": "gold", "purple": "magenta", "pink": "magenta"}

HOLD_SECONDS = 0.5
GRAB_RADIUS = 70.0


def resolve_color(name: str) -> str | None:
    name = name.lower()
    name = ALIASES.get(name, name)
    return name if name in PALETTE else None


@dataclass
class Settings:
    color: str = "cyan"
    thickness: int = 6
    glow: float = 1.0          # 0..2.5
    hud: bool = True
    snap: bool = True
    mirror: bool = True
    scanlines: bool = True
    mouse: bool = False        # hand controls the real desktop mouse

    def to_dict(self):
        return asdict(self)

    def update(self, d: dict) -> dict:
        errors = {}
        for k, v in d.items():
            if v is None:
                continue
            if k == "color":
                c = resolve_color(str(v))
                if c:
                    self.color = c
                else:
                    errors[k] = f"use one of {list(PALETTE)}"
            elif k == "thickness":
                self.thickness = int(max(1, min(int(v), 40)))
            elif k == "glow":
                self.glow = float(max(0.0, min(float(v), 2.5)))
            elif k in ("hud", "snap", "mirror", "scanlines", "mouse"):
                setattr(self, k, bool(v))
            else:
                errors[k] = "unknown setting"
        return errors


@dataclass
class Button:
    name: str
    label: str
    kind: str                  # color | action | toggle
    rect: tuple[int, int, int, int]   # x0, y0, x1, y1

    def contains(self, p, pad: int = 6) -> bool:
        x0, y0, x1, y1 = self.rect
        return x0 - pad <= p[0] <= x1 + pad and y0 - pad <= p[1] <= y1 + pad

    @property
    def center(self):
        x0, y0, x1, y1 = self.rect
        return (x0 + x1) // 2, (y0 + y1) // 2


def layout_buttons(w: int, h: int) -> list[Button]:
    top, bh = 18, 46
    cw, gap, aw = 46, 8, 78
    actions = [("undo", "UNDO"), ("redo", "REDO"), ("clear", "CLEAR"), ("snap", "SNAP"), ("save", "SAVE"),
               ("mouse", "MOUSE"), ("jarvis", "JARVIS")]
    total = len(PALETTE) * (cw + gap) + 18 + len(actions) * (aw + gap) - gap
    x = (w - total) // 2
    out = []
    for name in PALETTE:
        out.append(Button(name, name[:3].upper(), "color", (x, top, x + cw, top + bh)))
        x += cw + gap
    x += 18
    for name, label in actions:
        out.append(Button(name, label, "toggle" if name in ("snap", "mouse") else "action", (x, top, x + aw, top + bh)))
        x += aw + gap
    return out


class Interaction:
    def __init__(self, store: StrokeStore, settings: Settings, w: int = 1280, h: int = 720):
        self.store, self.settings = store, settings
        self.w, self.h = w, h
        self.buttons = layout_buttons(w, h)
        self.toolbar_bottom = max(b.rect[3] for b in self.buttons) + 14
        self.hands: dict[str, HandState] = {}
        self.primary: str | None = None
        self.mode = "no hand"
        self.prev_gesture = "none"
        self.cursor = None
        self.pointer = None           # cursor used for button hover (pinch point while pinching)
        self.hover: str | None = None
        self.flash: dict[str, float] = {}     # button -> click time
        self.hold_kind: str | None = None
        self.hold_start = 0.0
        self.hold_progress = 0.0
        self.hold_latched = False
        self.drag = None              # {base, idx, anchor}
        self.twohand = None           # {base, a0, b0}
        self.twohand_info = None      # (pa, pb, scale, angle) for HUD
        self.events: deque = deque(maxlen=32)   # (kind, payload) consumed by the renderer/engine

    # ---------------------------------------------------------------------------------------
    def button_at(self, p):
        if p is None:
            return None
        for b in self.buttons:
            if b.contains(p):
                return b
        return None

    def press(self, name: str, now: float):
        """Execute a toolbar action (also used by HTTP endpoints)."""
        self.flash[name] = now
        if name in PALETTE:
            self.settings.color = name
        elif name == "undo":
            self.finish_stroke()
            self.store.undo()
        elif name == "redo":
            self.store.redo()
        elif name == "clear":
            self.clear()
        elif name == "snap":
            self.settings.snap = not self.settings.snap
        elif name == "save":
            self.events.append(("save", None))
        elif name == "mouse":
            self.set_mouse(not self.settings.mouse)
        elif name == "jarvis":
            self.events.append(("jarvis_listen", None))

    def set_mouse(self, on: bool):
        if bool(on) == self.settings.mouse:
            return
        self.settings.mouse = bool(on)
        self.finish_stroke()
        self._end_drag()
        self.events.append(("mouse_on" if on else "mouse_off", None))

    def clear(self):
        self.store.cancel()
        old = self.store.clear()
        if old:
            self.events.append(("dissolve", old))

    def finish_stroke(self):
        if self.store.current is not None:
            st = self.store.end(snap=self.settings.snap)
            if st is not None and st.kind != "free":
                self.events.append(("snapped", st))

    def _end_drag(self):
        self.drag = None

    # ---------------------------------------------------------------------------------------
    def update(self, observations: list[tuple[str, np.ndarray]], now: float):
        """observations: list of (handedness label, (21,3) pixel landmarks)."""
        seen = set()
        for i, (label, pts) in enumerate(observations):
            key = label if label not in seen else f"{label}{i}"
            seen.add(key)
            hs = self.hands.get(key) or self.hands.setdefault(key, HandState(key))
            hs.update(pts, now)
        for key in list(self.hands):
            if key not in seen:
                del self.hands[key]

        if not self.hands:
            self.finish_stroke()
            self._end_drag()
            self.twohand = self.twohand_info = None
            self._reset_hold()
            self.mode, self.cursor, self.pointer, self.hover = "no hand", None, None, None
            self.prev_gesture = "none"
            self.primary = None
            return

        # ---- two-hand pinch: scale + rotate the whole drawing ----
        hands = list(self.hands.values())
        pinchers = [h for h in hands if h.gesture == "pinch"]
        if len(pinchers) >= 2:
            a, b = pinchers[0], pinchers[1]
            pa, pb = np.array(a.pinch_pt), np.array(b.pinch_pt)
            if self.twohand is None:
                self.finish_stroke()
                self._end_drag()
                self.twohand = {"base": self.store.snapshot(), "a0": pa, "b0": pb, "moved": False}
            t = self.twohand
            d0 = max(float(np.linalg.norm(t["b0"] - t["a0"])), 1.0)
            d1 = max(float(np.linalg.norm(pb - pa)), 1.0)
            scale = float(np.clip(d1 / d0, 0.15, 8.0))
            ang = math.atan2(*(pb - pa)[::-1]) - math.atan2(*(t["b0"] - t["a0"])[::-1])
            if not t["moved"] and t["base"] and (abs(scale - 1) > 0.03 or abs(ang) > 0.03):
                t["moved"] = True
                self.store.checkpoint(t["base"])
            self.store.apply_transform(t["base"], None, (t["a0"] + t["b0"]) / 2, (pa + pb) / 2, scale, ang)
            self.twohand_info = (tuple(pa), tuple(pb), scale, math.degrees(ang))
            self.mode = "scale/rotate"
            self.cursor = self.pointer = None
            self.hover = None
            self._reset_hold()
            self.prev_gesture = "twohand"
            return
        if self.twohand is not None:
            self.twohand = self.twohand_info = None
            self.prev_gesture = "none"   # require a fresh pinch edge before drag/click

        # ---- choose primary hand ----
        engaged = self.store.current is not None or self.drag is not None or self.hold_kind is not None
        if self.primary not in self.hands or (not engaged and self.hands[self.primary].gesture in ("other", "none")):
            active = [h for h in hands if h.gesture in ("point", "pinch", "palm", "fist", "two")]
            new = (active[0] if active else hands[0]).label
            if new != self.primary:
                self.finish_stroke()
                self._end_drag()
                self._reset_hold()
                self.prev_gesture = "none"
            self.primary = new
        hand = self.hands[self.primary]
        g = hand.gesture
        self.cursor = hand.tip
        self.pointer = hand.pinch_pt if g == "pinch" else hand.tip
        btn = self.button_at(self.pointer) if g in ("pinch", "two", "point", "other") else None
        self.hover = btn.name if btn else None

        if self.settings.mouse:
            self._mouse_mode(hand, g, btn, now)
            self.prev_gesture = g
            return

        if g != "point":
            self.finish_stroke()
        if g != "pinch":
            self._end_drag()

        # ---- hold gestures: palm = clear, fist = undo ----
        if g in ("palm", "fist"):
            if self.hold_kind != g:
                self.hold_kind, self.hold_start, self.hold_latched = g, now, False
            self.hold_progress = min((now - self.hold_start) / HOLD_SECONDS, 1.0)
            if self.hold_progress >= 1.0 and not self.hold_latched:
                self.hold_latched = True
                if g == "palm":
                    self.clear()
                    self.events.append(("cleared", hand.palm_center))
                else:
                    self.finish_stroke()
                    if self.store.undo():
                        self.events.append(("undone", hand.palm_center))
            self.mode = ("clear" if g == "palm" else "undo") + (" ✓" if self.hold_latched else " (hold)")
        else:
            self._reset_hold()

        if g == "point":
            if self.cursor[1] < self.toolbar_bottom:
                self.finish_stroke()          # no ink inside the toolbar band
                self.mode = "hover"
            else:
                if self.store.current is None:
                    self.store.begin(self.cursor, self.settings.color, self.settings.thickness)
                else:
                    self.store.extend(self.cursor)
                self.mode = "draw"
        elif g == "pinch":
            if self.prev_gesture != "pinch":          # rising edge
                if btn is not None:
                    self.press(btn.name, now)
                    self.drag = None
                    self.mode = "click"
                    hand.click_consumed = True
                else:
                    hand.click_consumed = False
                    idx = self.store.nearest(self.pointer, GRAB_RADIUS)
                    if self.store.strokes:
                        self.drag = {"base": self.store.snapshot(), "idx": idx, "anchor": np.array(self.pointer)}
            if self.drag is not None:
                d = self.drag
                if not d.get("moved") and np.linalg.norm(np.array(self.pointer) - d["anchor"]) > 4:
                    d["moved"] = True
                    self.store.checkpoint(d["base"])
                self.store.apply_transform(d["base"], d["idx"], d["anchor"], np.array(self.pointer))
                self.mode = "grab stroke" if d["idx"] is not None else "grab all"
            elif getattr(hand, "click_consumed", False):
                self.mode = "click"
            else:
                self.mode = "pinch"
        elif g in ("two", "other"):
            self.mode = "hover"
        self.prev_gesture = g

    def _mouse_mode(self, hand, g, btn, now):
        """Desktop-mouse mode: no drawing. The engine drives the OS pointer from `hand`.
        Toolbar buttons still work with a pinch; open palm held = leave mouse mode."""
        self.finish_stroke()
        self._end_drag()
        if g == "palm":
            if self.hold_kind != g:
                self.hold_kind, self.hold_start, self.hold_latched = g, now, False
            self.hold_progress = min((now - self.hold_start) / (HOLD_SECONDS * 2), 1.0)
            if self.hold_progress >= 1.0 and not self.hold_latched:
                self.hold_latched = True
                self.set_mouse(False)
                self.mode = "mouse off"
                return
            self.mode = "mouse exit (hold)"
            return
        self._reset_hold()
        if g == "pinch" and self.prev_gesture != "pinch" and btn is not None:
            self.press(btn.name, now)
            hand.click_consumed = True
            self.mode = "click"
            return
        if g == "pinch" and getattr(hand, "click_consumed", False):
            self.mode = "click"
            return
        hand.click_consumed = False
        self.mode = {"point": "mouse move", "pinch": "mouse click", "two": "mouse scroll",
                     "fist": "mouse pause"}.get(g, "mouse")

    def _reset_hold(self):
        self.hold_kind, self.hold_progress, self.hold_latched = None, 0.0, False
