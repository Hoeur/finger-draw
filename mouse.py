"""Drive the real desktop pointer from hand gestures via a virtual uinput device (works on Wayland + X11).

Needs write access to /dev/uinput (see setup-mouse.sh). Device = absolute pointer like a VM "tablet",
so the camera's active area maps straight onto the whole desktop.

Gestures (mouse mode):
  point            move cursor (index fingertip)
  pinch  quick     left click            pinch + move   drag (left button held)
  pinch  hold 0.7s right click (release without moving)
  two fingers      scroll (move hand up/down)
  fist             clutch: cursor frozen, re-position your hand
"""
from __future__ import annotations

import time

import numpy as np

ABS_MAX = 65535
ACTIVE = (0.18, 0.20, 0.82, 0.85)   # camera-frame region (x0, y0, x1, y1) mapped to the full desktop
DRAG_PX = 22                          # pinch movement (camera px) that turns a click into a drag
RIGHT_HOLD = 0.7
SCROLL_PX = 18                        # camera px per wheel notch


class MouseController:
    def __init__(self):
        self.ui = None
        self.error: str | None = None
        self.state = "idle"
        self.pos = np.array([0.5, 0.5])
        self.pinch = None          # {"t0", "anchor", "pos0", "drag"}
        self.scroll_y = None
        self.clicks = 0

    # -- device ---------------------------------------------------------------------------
    def _ensure(self) -> bool:
        if self.ui is not None:
            return True
        try:
            from evdev import AbsInfo, UInput, ecodes as e
            caps = {
                e.EV_KEY: [e.BTN_LEFT, e.BTN_RIGHT, e.BTN_MIDDLE],
                e.EV_REL: [e.REL_WHEEL, e.REL_HWHEEL],
                e.EV_ABS: [(e.ABS_X, AbsInfo(0, 0, ABS_MAX, 0, 0, 0)),
                           (e.ABS_Y, AbsInfo(0, 0, ABS_MAX, 0, 0, 0))],
            }
            self.ui = UInput(caps, name="HoloDraw Hand Mouse", vendor=0x1209, product=0x4844)
            self._e = e
            self.error = None
            return True
        except PermissionError:
            self.error = "no permission for /dev/uinput - run ./setup-mouse.sh once"
        except Exception as ex:  # noqa: BLE001
            msg = str(ex)
            self.error = ("no permission for /dev/uinput - run ./setup-mouse.sh once"
                          if "cannot be opened" in msg or "ermission" in msg else f"uinput unavailable: {msg}")
        return False

    @property
    def available(self) -> bool:
        return self._ensure()

    def _move(self, p):
        e = self._e
        self.pos = np.clip(p, 0, 1)
        self.ui.write(e.EV_ABS, e.ABS_X, int(self.pos[0] * ABS_MAX))
        self.ui.write(e.EV_ABS, e.ABS_Y, int(self.pos[1] * ABS_MAX))
        self.ui.syn()

    def _button(self, btn, down: bool):
        self.ui.write(self._e.EV_KEY, btn, 1 if down else 0)
        self.ui.syn()

    def _click(self, btn):
        self._button(btn, True)
        time.sleep(0.012)
        self._button(btn, False)
        self.clicks += 1

    # -- mapping --------------------------------------------------------------------------
    @staticmethod
    def to_screen(pt, w, h):
        x0, y0, x1, y1 = ACTIVE
        return np.array([(pt[0] / w - x0) / (x1 - x0), (pt[1] / h - y0) / (y1 - y0)])

    # -- per-frame update -----------------------------------------------------------------
    def update(self, hand, w: int, h: int, now: float):
        """hand: interaction HandState (gesture, tip, pinch_pt). Call once per processed frame."""
        if not self._ensure():
            self.state = "unavailable"
            return
        e = self._e
        g = hand.gesture
        if g != "pinch" and self.pinch is not None:
            self._end_pinch(now)
        if g != "two":
            self.scroll_y = None

        if g == "point":
            self._move(self.to_screen(hand.tip, w, h))
            self.state = "move"
        elif g == "pinch":
            pp = np.array(hand.pinch_pt, np.float32)
            if self.pinch is None:
                # freeze the cursor where it was: pinching pulls the fingertip toward the thumb
                self.pinch = {"t0": now, "anchor": pp, "pos0": self.pos.copy(), "drag": False}
            pc = self.pinch
            dist = float(np.linalg.norm(pp - pc["anchor"]))
            if not pc["drag"] and dist > DRAG_PX:
                pc["drag"] = True
                self._button(e.BTN_LEFT, True)
            if pc["drag"]:
                x0, y0, x1, y1 = ACTIVE
                d = (pp - pc["anchor"]) / np.array([w * (x1 - x0), h * (y1 - y0)])
                self._move(pc["pos0"] + d)
                self.state = "drag"
            else:
                self.state = "right?" if now - pc["t0"] > RIGHT_HOLD else "press"
        elif g == "two":
            y = float(hand.tip[1])
            if self.scroll_y is None:
                self.scroll_y = y
            steps = int((self.scroll_y - y) / SCROLL_PX)
            if steps:
                self.ui.write(e.EV_REL, e.REL_WHEEL, int(np.clip(steps, -5, 5)))
                self.ui.syn()
                self.scroll_y -= steps * SCROLL_PX
            self.state = "scroll"
        else:
            self.state = "pause" if g == "fist" else "idle"

    def _end_pinch(self, now):
        pc, self.pinch = self.pinch, None
        if pc["drag"]:
            self._button(self._e.BTN_LEFT, False)
        elif now - pc["t0"] > RIGHT_HOLD:
            self._click(self._e.BTN_RIGHT)
        else:
            self._click(self._e.BTN_LEFT)

    def release(self, now: float | None = None):
        """Leaving mouse mode / hand lost: never leave a button stuck down."""
        if self.pinch is not None and self.ui is not None:
            if self.pinch["drag"]:
                self._button(self._e.BTN_LEFT, False)
            self.pinch = None
        self.scroll_y = None
        self.state = "idle"

    def status(self) -> dict:
        return {"state": self.state, "error": self.error, "clicks": self.clicks,
                "pos": [round(float(v), 3) for v in self.pos]}
