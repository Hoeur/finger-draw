"""Holographic renderer: neon strokes with bloom, JARVIS-style HUD, particles, air-buttons.

Performance rules (1280x720 @ 30 fps, CPU only):
  * the static stroke layer is only redrawn when the stroke store version changes;
  * bloom is computed on a 1/4 (and 1/8) size copy, then upscaled and added;
  * all full-frame compositing uses cv2 ops (multiply/add/addWeighted), never numpy boolean masks.
"""
from __future__ import annotations

import math
import random
import time

import cv2
import numpy as np

from gestures import BONES
from interaction import PALETTE, Interaction
from strokes import Stroke

AA = cv2.LINE_AA
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_D = cv2.FONT_HERSHEY_DUPLEX
HUD_CYAN = (255, 215, 60)
HUD_DIM = (150, 110, 30)
GOLD = PALETTE["gold"]
RED = PALETTE["red"]


def sc(c, k: float):
    return tuple(int(min(255, v * k)) for v in c)


def core_color(c):
    """Hot, nearly-white core of a neon tube."""
    return tuple(int(v * 0.45 + 255 * 0.55) for v in c)


def chamfer_poly(x0, y0, x1, y1, cut=8):
    return np.array([(x0 + cut, y0), (x1, y0), (x1, y1 - cut), (x1 - cut, y1), (x0, y1), (x0, y0 + cut)], np.int32)


# ---------------------------------------------------------------------------------------------
# Strokes
# ---------------------------------------------------------------------------------------------
def draw_polyline(img, pts: np.ndarray, color, thick: float):
    p = np.round(pts * 16).astype(np.int32)
    t = max(1, int(round(thick)))
    cv2.polylines(img, [p], False, color, t, AA, shift=4)
    cv2.polylines(img, [p], False, core_color(color), max(1, t // 3), AA, shift=4)


def draw_ring(img, s: Stroke, t: float, color=None):
    """Holographic ring: faint base circle, rotating dash ring, counter-rotating inner arcs, ticks."""
    col = color or PALETTE.get(s.color, HUD_CYAN)
    c = tuple(int(v) for v in s.pts[0])
    r = max(int(s.radius), 4)
    th = max(1, int(round(s.thickness)))
    rot = (t * 40) % 360
    cv2.circle(img, c, r, sc(col, 0.35), max(1, th // 2), AA)
    n = 12
    for i in range(n):
        a0 = rot + i * 360 / n
        cv2.ellipse(img, c, (r, r), 0, a0, a0 + 360 / n * 0.6, col, th, AA)
    if th >= 8:
        for i in range(n):
            a0 = rot + i * 360 / n
            cv2.ellipse(img, c, (r, r), 0, a0, a0 + 360 / n * 0.6, core_color(col), max(1, th // 4), AA)
    ri = int(r * 0.8)
    if ri > 6:
        for i in range(3):
            a0 = -rot * 1.6 + i * 120
            cv2.ellipse(img, c, (ri, ri), 0, a0, a0 + 75, sc(col, 0.8), max(1, th // 2), AA)
    ro = int(r * 1.13) + th
    for i in range(4):
        a = math.radians(rot * 0.5 + i * 90)
        p0 = (int(c[0] + math.cos(a) * ro), int(c[1] + math.sin(a) * ro))
        p1 = (int(c[0] + math.cos(a) * (ro + 8)), int(c[1] + math.sin(a) * (ro + 8)))
        cv2.line(img, p0, p1, sc(col, 0.9), 2, AA)
    cv2.circle(img, c, 2, core_color(col), -1, AA)


def draw_stroke(img, s: Stroke, t: float = 0.0):
    if s.kind == "ring":
        draw_ring(img, s, t)
    else:
        draw_polyline(img, s.pts, PALETTE.get(s.color, HUD_CYAN), s.thickness)


def bloom(layer: np.ndarray) -> np.ndarray:
    """Two-scale soft glow computed at 1/4 and 1/8 resolution."""
    h, w = layer.shape[:2]
    q = cv2.resize(layer, (w // 4, h // 4), interpolation=cv2.INTER_AREA)
    g1 = cv2.GaussianBlur(q, (0, 0), 2.2)
    e = cv2.resize(q, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
    g2 = cv2.GaussianBlur(e, (0, 0), 3.0)
    g = cv2.addWeighted(g1, 1.0, cv2.resize(g2, (w // 4, h // 4), interpolation=cv2.INTER_LINEAR), 1.4, 0)
    return cv2.resize(g, (w, h), interpolation=cv2.INTER_LINEAR)


def export_image(strokes: list[Stroke], w: int, h: int, glow: float = 1.0, bg: str = "dark") -> np.ndarray:
    layer = np.zeros((h, w, 3), np.uint8)
    for s in strokes:
        draw_stroke(layer, s, 0.0)
    out = cv2.addWeighted(layer, 1.0, bloom(layer), 1.6 * max(glow, 0.3), 0)
    if bg == "transparent":
        alpha = out.max(axis=2)
        safe = np.maximum(alpha, 1)[..., None].astype(np.float32)
        rgb = np.clip(out.astype(np.float32) * 255.0 / safe, 0, 255).astype(np.uint8)
        return np.dstack([rgb, alpha])
    base = np.full((h, w, 3), (18, 10, 4), np.uint8)
    return cv2.add(base, out)


# ---------------------------------------------------------------------------------------------
# Particles
# ---------------------------------------------------------------------------------------------
class Particles:
    def __init__(self, cap: int = 500):
        self.cap = cap
        self.pos = np.zeros((0, 2), np.float32)
        self.vel = np.zeros((0, 2), np.float32)
        self.life = np.zeros(0, np.float32)
        self.max_life = np.zeros(0, np.float32)
        self.col = np.zeros((0, 3), np.float32)

    def spawn(self, pts, color, speed=60.0, life=0.6, jitter=0.0):
        pts = np.atleast_2d(np.asarray(pts, np.float32))
        n = len(pts)
        if n == 0:
            return
        ang = np.random.uniform(0, 2 * np.pi, n)
        spd = np.random.uniform(0.3, 1.0, n) * speed
        vel = np.stack([np.cos(ang) * spd, np.sin(ang) * spd], 1).astype(np.float32)
        if jitter:
            pts = pts + np.random.normal(0, jitter, pts.shape).astype(np.float32)
        lf = np.random.uniform(0.6, 1.0, n).astype(np.float32) * life
        cols = np.tile(np.asarray(color, np.float32), (n, 1)) if np.ndim(color) == 1 else np.asarray(color, np.float32)
        self.pos = np.vstack([self.pos, pts])[-self.cap:]
        self.vel = np.vstack([self.vel, vel])[-self.cap:]
        self.life = np.concatenate([self.life, lf])[-self.cap:]
        self.max_life = np.concatenate([self.max_life, lf])[-self.cap:]
        self.col = np.vstack([self.col, cols])[-self.cap:]

    def update(self, dt: float):
        if not len(self.life):
            return
        self.pos += self.vel * dt
        self.vel *= max(0.0, 1 - 2.2 * dt)
        self.vel[:, 1] -= 10 * dt      # holographic "float up"
        self.life -= dt
        keep = self.life > 0
        if not keep.all():
            self.pos, self.vel, self.life = self.pos[keep], self.vel[keep], self.life[keep]
            self.max_life, self.col = self.max_life[keep], self.col[keep]

    def draw(self, img):
        if not len(self.life):
            return
        k = np.clip(self.life / np.maximum(self.max_life, 1e-3), 0, 1)
        cols = (self.col * (0.35 + 0.65 * k[:, None])).astype(int).tolist()
        pos = self.pos.astype(int).tolist()
        rad = (1 + 2 * k).astype(int).tolist()
        for (x, y), c, r in zip(pos, cols, rad):
            cv2.circle(img, (x, y), r, c, -1, AA)

    def __len__(self):
        return len(self.life)


# ---------------------------------------------------------------------------------------------
# Renderer
# ---------------------------------------------------------------------------------------------
class HoloRenderer:
    def __init__(self, w: int = 1280, h: int = 720):
        self.w, self.h = w, h
        self.particles = Particles(500)
        self._stroke_key = None
        self._stroke_layer = np.zeros((h, w, 3), np.uint8)
        self._fx = np.zeros((h, w, 3), np.uint8)
        self.ghost = None             # (image, t0) fading copy of cleared strokes
        self.shockwaves: list[tuple[tuple, float, tuple]] = []
        self.toast: tuple[str, float] | None = None
        self._build_static()

    # -- precomputed layers --------------------------------------------------------------------
    def _build_static(self):
        w, h = self.w, self.h
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        d = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        v = np.clip(0.86 - 0.40 * d ** 2, 0.30, 0.86)
        # cool holographic tint: keep blue, cut red a bit
        self.vignette = np.dstack([v * 0.95, v * 0.86, v * 0.70]).clip(0, 1).__mul__(255).astype(np.uint8)
        # smooth (sinusoidal) scanlines: hard 1-px lines inflate the MJPEG stream by ~40%, this costs ~9%
        prof = ((0.5 + 0.5 * np.cos(2 * np.pi * np.arange(h) / 4)) * 16).astype(np.uint8)
        self.scan = np.ascontiguousarray(np.broadcast_to(prof[:, None, None], (h, w, 3)))
        s = np.zeros((h, w, 3), np.uint8)
        grid = (34, 22, 6)
        for x in range(0, w, 80):
            cv2.line(s, (x, 0), (x, h), grid, 1)
        for y in range(0, h, 80):
            cv2.line(s, (0, y), (w, y), grid, 1)
        m, L = 14, 46
        for (cx, cy, dx, dy) in ((m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)):
            cv2.line(s, (cx, cy), (cx + dx * L, cy), HUD_CYAN, 2, AA)
            cv2.line(s, (cx, cy), (cx, cy + dy * L), HUD_CYAN, 2, AA)
            cv2.line(s, (cx + dx * 6, cy + dy * 6), (cx + dx * 18, cy + dy * 6), HUD_DIM, 1, AA)
        for y in range(120, h - 120, 12):   # side rulers
            ln = 10 if y % 60 == 0 else 5
            cv2.line(s, (4, y), (4 + ln, y), HUD_DIM, 1)
            cv2.line(s, (w - 4 - ln, y), (w - 4, y), HUD_DIM, 1)
        cx, cy = w // 2, h // 2
        cv2.circle(s, (cx, cy), 4, HUD_DIM, 1, AA)
        for a in range(0, 360, 90):
            r = math.radians(a)
            cv2.line(s, (int(cx + 10 * math.cos(r)), int(cy + 10 * math.sin(r))),
                     (int(cx + 18 * math.cos(r)), int(cy + 18 * math.sin(r))), HUD_DIM, 1, AA)
        # readout panels
        cv2.polylines(s, [chamfer_poly(18, h - 150, 360, h - 20, 12)], True, sc(HUD_CYAN, 0.7), 1, AA)
        cv2.polylines(s, [chamfer_poly(w - 250, h - 96, w - 18, h - 20, 12)], True, sc(HUD_CYAN, 0.7), 1, AA)
        self.static_hud = s

    # -- events ---------------------------------------------------------------------------------
    def handle_event(self, kind: str, payload, now: float, settings):
        if kind == "dissolve":
            strokes: list[Stroke] = payload
            ghost = np.zeros((self.h, self.w, 3), np.uint8)
            pts, cols = [], []
            for s in strokes:
                draw_stroke(ghost, s, now)
                if s.kind == "ring":
                    a = np.linspace(0, 2 * np.pi, 40, endpoint=False)
                    sp = s.pts[0] + np.stack([np.cos(a), np.sin(a)], 1) * s.radius
                else:
                    sp = s.pts
                pts.append(sp)
                cols += [PALETTE.get(s.color, HUD_CYAN)] * len(sp)
            self.ghost = (ghost, now)
            if pts:
                allp = np.vstack(pts)
                cols = np.array(cols, np.float32)
                if len(allp) > 380:
                    idx = np.random.choice(len(allp), 380, replace=False)
                    allp, cols = allp[idx], cols[idx]
                self.particles.spawn(allp, cols, speed=140, life=1.1, jitter=3)
        elif kind == "cleared":
            self.shockwaves.append((payload, now, PALETTE["red"]))
            self.show_toast("CANVAS PURGED", now)
        elif kind == "undone":
            self.shockwaves.append((payload, now, GOLD))
            self.show_toast("UNDO", now)
        elif kind == "snapped":
            s: Stroke = payload
            col = PALETTE.get(s.color, HUD_CYAN)
            if s.kind == "ring":
                a = np.linspace(0, 2 * np.pi, 60, endpoint=False)
                pts = s.pts[0] + np.stack([np.cos(a), np.sin(a)], 1) * s.radius
            else:
                pts = np.linspace(s.pts[0], s.pts[-1], 40)
            self.particles.spawn(pts, col, speed=90, life=0.7)
            self.show_toast("SHAPE LOCKED: " + s.kind.upper(), now)
        elif kind == "toast":
            self.show_toast(payload, now)
        elif kind == "mouse_on":
            self.show_toast("MOUSE CONTROL ENGAGED  -  OPEN PALM (HOLD) TO EXIT", now)
        elif kind == "mouse_off":
            self.show_toast("MOUSE CONTROL RELEASED", now)
        elif kind == "jarvis_listen":
            self.show_toast("J.A.R.V.I.S. LISTENING...", now)

    def show_toast(self, msg: str, now: float):
        self.toast = (msg, now)

    # -- main entry ------------------------------------------------------------------------------
    def render(self, frame: np.ndarray, ia: Interaction, stats: dict, now: float, dt: float) -> np.ndarray:
        st = ia.settings
        store = ia.store
        hud = st.hud
        # 1. background: vignette + cool tint, scanlines
        cv2.multiply(frame, self.vignette, frame, scale=1 / 255)
        if st.scanlines:
            cv2.subtract(frame, self.scan, frame)

        # 2. cached static strokes (rings are animated -> drawn per frame)
        key = store.version
        if key != self._stroke_key:
            self._stroke_layer[:] = 0
            for s in store.strokes:
                if s.kind != "ring":
                    draw_stroke(self._stroke_layer, s)
            self._stroke_key = key
        fx = self._fx
        # static HUD (grid/panels) is NOT bloomed: blurring a full-frame grid washes the camera image out
        np.copyto(fx, self._stroke_layer)
        for s in store.strokes:
            if s.kind == "ring":
                draw_ring(fx, s, now)
        if store.current is not None and len(store.current) >= 1:
            pts = np.array(store.current, np.float32)
            if len(pts) == 1:
                pts = np.vstack([pts, pts + 0.5])
            draw_polyline(fx, pts, PALETTE[store.current_style[0]], store.current_style[1])

        # ghost of cleared drawing
        if self.ghost is not None:
            img, t0 = self.ghost
            k = 1 - (now - t0) / 0.45
            if k <= 0:
                self.ghost = None
            else:
                cv2.addWeighted(fx, 1.0, img, k * k, 0, fx)

        # 3. particles (trail while drawing)
        if ia.mode == "draw" and ia.cursor is not None:
            cur = np.array(ia.cursor, np.float32)
            self.particles.spawn(np.repeat(cur[None], 3, 0), PALETTE[st.color], speed=70, life=0.55, jitter=st.thickness * 0.4)
        self.particles.update(dt)
        self.particles.draw(fx)

        texts: list[tuple] = []   # crisp text drawn after compositing
        if hud:
            self._draw_sweep(fx, now)
            self._draw_buttons(fx, ia, now, texts)
            for hs in ia.hands.values():
                self._draw_skeleton(fx, hs)
            self._draw_effects(fx, now)
            if ia.hold_kind and ia.hold_progress > 0 and ia.primary in ia.hands:
                self._draw_hold(fx, ia, texts)
            if ia.twohand_info:
                self._draw_twohand(fx, ia.twohand_info, texts)
            if ia.cursor is not None:
                self._draw_reticle(fx, ia, now, texts)
            elif not ia.hands:
                self._draw_scanning(fx, now, texts)
        else:
            if ia.cursor is not None:
                cv2.circle(fx, tuple(int(v) for v in ia.cursor), 6, PALETTE[st.color], 2, AA)

        # 4. bloom + flicker composite
        flick = 0.86 if random.random() < 0.04 else 1.0
        if st.glow > 0.01:
            cv2.addWeighted(frame, 1.0, bloom(fx), 1.5 * st.glow * flick, 0, frame)
        cv2.addWeighted(frame, 1.0, fx, flick, 0, frame)
        if hud:
            cv2.add(frame, self.static_hud, frame)

        # 5. text
        if hud:
            self._readouts(texts, ia, stats, now)
        if self.toast:
            msg, t0 = self.toast
            age = now - t0
            if age > 1.6:
                self.toast = None
            else:
                k = min(1.0, (1.6 - age) / 0.4)
                (tw, _), _ = cv2.getTextSize(msg, FONT_D, 0.9, 2)
                texts.append((msg, (self.w // 2 - tw // 2, 120), 0.9, sc(HUD_CYAN, k), 2, FONT_D))
        for t in texts:
            s, org, scale, col, th = t[:5]
            font = t[5] if len(t) > 5 else FONT
            # offset shadow (a thicker outline would drift: Hershey advance grows with thickness)
            cv2.putText(frame, s, (org[0] + 1, org[1] + 1), font, scale, (0, 0, 0), th, AA)
            cv2.putText(frame, s, org, font, scale, col, th, AA)
        return frame

    # -- HUD pieces --------------------------------------------------------------------------------
    def _draw_sweep(self, fx, now):
        y = int((now * 140) % (self.h + 120)) - 60
        for i, k in enumerate((0.5, 0.25, 0.12, 0.06)):
            yy = y - i * 5
            if 0 <= yy < self.h:
                cv2.line(fx, (0, yy), (self.w, yy), sc(HUD_CYAN, k), 1)

    def _draw_buttons(self, fx, ia: Interaction, now, texts):
        st = ia.settings
        for b in ia.buttons:
            x0, y0, x1, y1 = b.rect
            col = PALETTE[b.name] if b.kind == "color" else HUD_CYAN
            hover = ia.hover == b.name
            active = (b.kind == "color" and st.color == b.name) or (b.name == "snap" and st.snap) or (b.name == "mouse" and st.mouse)
            flash = max(0.0, 1 - (now - ia.flash.get(b.name, -9)) / 0.35)
            poly = chamfer_poly(x0, y0, x1, y1, 8)
            if b.kind == "color":
                fill = 0.06 + (0.10 if hover else 0) + 0.5 * flash
            else:
                fill = 0.07 + (0.14 if hover else 0) + (0.10 if active else 0) + 0.5 * flash
            cv2.fillPoly(fx, [poly], sc(col, fill), AA)
            cv2.polylines(fx, [poly], True, sc(col, 1.0 if (hover or active) else 0.55), 2 if hover else 1, AA)
            if b.kind == "color":
                cv2.circle(fx, ((x0 + x1) // 2, (y0 + y1) // 2), 12 if active else 10, col, -1, AA)
                if active:
                    cv2.circle(fx, ((x0 + x1) // 2, (y0 + y1) // 2), 17, sc(col, 0.8), 1, AA)
            if active:
                cv2.line(fx, (x0 + 6, y1 + 5), (x1 - 6, y1 + 5), col, 2, AA)
            if hover:
                pad = 6
                cv2.polylines(fx, [chamfer_poly(x0 - pad, y0 - pad, x1 + pad, y1 + pad, 10)], True, sc(col, 0.9), 1, AA)
            if b.kind != "color":
                (tw, th), _ = cv2.getTextSize(b.label, FONT, 0.45, 1)
                bright = hover or active or flash > 0
                texts.append((b.label, ((x0 + x1) // 2 - tw // 2, (y0 + y1) // 2 + th // 2), 0.45,
                              (255, 255, 255) if bright else sc(col, 0.95), 1))
        if ia.hover:
            b = next(b for b in ia.buttons if b.name == ia.hover)
            hint = "PINCH TO SELECT"
            (tw, _), _ = cv2.getTextSize(hint, FONT, 0.4, 1)
            texts.append((hint, (b.center[0] - tw // 2, b.rect[3] + 22), 0.4, HUD_CYAN, 1))

    def _draw_skeleton(self, fx, hs):
        p = hs.pts[:, :2].astype(np.int32)
        bone = (255, 190, 40)
        segs = np.array([[p[a], p[b]] for a, b in BONES], np.int32)
        cv2.polylines(fx, list(segs), False, sc(bone, 0.75), 2, AA)
        for i, q in enumerate(p.tolist()):
            if i in (4, 8, 12, 16, 20):
                cv2.circle(fx, tuple(q), 7, sc(bone, 0.9), 1, AA)
                cv2.circle(fx, tuple(q), 3, (255, 255, 220), -1, AA)
            else:
                cv2.circle(fx, tuple(q), 3, sc(bone, 1.0), -1, AA)
        if hs.gesture == "pinch":
            cv2.line(fx, tuple(p[4]), tuple(p[8]), GOLD, 2, AA)

    def _draw_reticle(self, fx, ia: Interaction, now, texts):
        c = tuple(int(v) for v in (ia.pointer if ia.pointer is not None else ia.cursor))
        mode = ia.mode
        if mode == "draw":
            col = PALETTE[ia.settings.color]
        elif mode.startswith("grab") or mode in ("pinch", "click"):
            col = GOLD
        else:
            col = HUD_CYAN
        rot = (now * 120) % 360
        r = 28 if mode != "draw" else 22
        for k in range(3):
            a0 = rot + k * 120
            cv2.ellipse(fx, c, (r, r), 0, a0, a0 + 75, col, 2, AA)
        ri = r - 9
        for k in range(6):
            a0 = -rot * 1.5 + k * 60
            cv2.ellipse(fx, c, (ri, ri), 0, a0, a0 + 34, sc(col, 0.7), 1, AA)
        for a in (0, 90, 180, 270):
            ra = math.radians(a)
            cv2.line(fx, (int(c[0] + (r + 5) * math.cos(ra)), int(c[1] + (r + 5) * math.sin(ra))),
                     (int(c[0] + (r + 12) * math.cos(ra)), int(c[1] + (r + 12) * math.sin(ra))), col, 1, AA)
        if mode == "draw":
            cv2.circle(fx, c, max(2, ia.settings.thickness // 2), core_color(col), -1, AA)
        else:
            cv2.circle(fx, c, 3, col, -1, AA)
        label = mode.upper()
        texts.append((label, (c[0] + r + 16, c[1] - 6), 0.5, col, 1))
        texts.append((f"X{c[0]:04d} Y{c[1]:04d}", (c[0] + r + 16, c[1] + 12), 0.38, sc(HUD_CYAN, 0.85), 1))

    def _draw_hold(self, fx, ia: Interaction, texts):
        hs = ia.hands[ia.primary]
        c = tuple(int(v) for v in hs.palm_center)
        col = PALETTE["red"] if ia.hold_kind == "palm" else GOLD
        r = 54
        cv2.circle(fx, c, r, sc(col, 0.3), 1, AA)
        cv2.ellipse(fx, c, (r, r), -90, 0, 360 * ia.hold_progress, col, 4, AA)
        for k in range(24):
            a = math.radians(k * 15 - 90)
            on = k / 24 <= ia.hold_progress
            cv2.line(fx, (int(c[0] + (r + 6) * math.cos(a)), int(c[1] + (r + 6) * math.sin(a))),
                     (int(c[0] + (r + 12) * math.cos(a)), int(c[1] + (r + 12) * math.sin(a))),
                     col if on else sc(col, 0.25), 1, AA)
        label = ("PURGE" if ia.hold_kind == "palm" else "UNDO") + f" {int(ia.hold_progress * 100):3d}%"
        (tw, _), _ = cv2.getTextSize(label, FONT, 0.5, 1)
        texts.append((label, (c[0] - tw // 2, c[1] + r + 30), 0.5, col, 1))

    def _draw_twohand(self, fx, info, texts):
        pa, pb, scale, ang = info
        a = tuple(int(v) for v in pa)
        b = tuple(int(v) for v in pb)
        n = 18
        for i in range(0, n, 2):
            p0 = (int(a[0] + (b[0] - a[0]) * i / n), int(a[1] + (b[1] - a[1]) * i / n))
            p1 = (int(a[0] + (b[0] - a[0]) * (i + 1) / n), int(a[1] + (b[1] - a[1]) * (i + 1) / n))
            cv2.line(fx, p0, p1, GOLD, 2, AA)
        for p in (a, b):
            cv2.circle(fx, p, 14, GOLD, 2, AA)
            cv2.circle(fx, p, 4, core_color(GOLD), -1, AA)
        m = ((a[0] + b[0]) // 2, (a[1] + b[1]) // 2)
        texts.append((f"SCALE {scale:4.2f}x  ROT {ang:+5.1f}", (m[0] - 90, m[1] - 18), 0.55, GOLD, 1))

    def _draw_effects(self, fx, now):
        keep = []
        for c, t0, col in self.shockwaves:
            age = now - t0
            if age < 0.6:
                k = 1 - age / 0.6
                cv2.circle(fx, tuple(int(v) for v in c), int(40 + age * 600), sc(col, k), 3, AA)
                cv2.circle(fx, tuple(int(v) for v in c), int(20 + age * 380), sc(col, k * 0.5), 1, AA)
                keep.append((c, t0, col))
        self.shockwaves = keep

    def _draw_scanning(self, fx, now, texts):
        c = (self.w // 2, self.h // 2)
        rot = (now * 90) % 360
        cv2.ellipse(fx, c, (60, 60), 0, rot, rot + 50, sc(HUD_CYAN, 0.6), 2, AA)
        cv2.ellipse(fx, c, (60, 60), 0, rot + 180, rot + 230, sc(HUD_CYAN, 0.6), 2, AA)
        cv2.ellipse(fx, c, (44, 44), 0, -rot, -rot + 30, sc(HUD_CYAN, 0.4), 1, AA)
        if int(now * 2) % 2 == 0:
            msg = "SCANNING FOR HAND SIGNATURE"
            (tw, _), _ = cv2.getTextSize(msg, FONT, 0.5, 1)
            texts.append((msg, (c[0] - tw // 2, c[1] + 92), 0.5, sc(HUD_CYAN, 0.9), 1))

    def _readouts(self, texts, ia: Interaction, stats, now):
        h, w = self.h, self.w
        st = ia.settings
        col = HUD_CYAN
        x, y = 32, h - 124
        texts.append(("J.A.R.V.I.S  //  HOLO-DRAW  MK-2", (x, y), 0.45, (255, 255, 255), 1))
        rows = [
            ("MODE", ia.mode.upper()),
            ("COLOR", f"{st.color.upper()}   W {st.thickness}   GLOW {st.glow:.1f}"),
            ("OBJECTS", f"{len(ia.store)}   SNAP {'ON' if st.snap else 'OFF'}   HANDS {len(ia.hands)}"),
            ("SYS", f"{stats.get('fps', 0):4.1f} FPS  CAM {stats.get('camera_fps', 0):4.1f}  "
                    f"DET {stats.get('detect_fps', 0):4.1f}  {stats.get('process_ms', 0):4.1f} MS"),
        ]
        for i, (k, v) in enumerate(rows):
            yy = y + 24 + i * 22
            texts.append((k, (x, yy), 0.42, sc(col, 0.75), 1))
            texts.append((v, (x + 78, yy), 0.42, PALETTE[st.color] if k == "COLOR" else col, 1))
        lt = time.localtime()
        texts.append((time.strftime("%H:%M:%S", lt), (w - 236, h - 56), 0.9, col, 2, FONT_D))
        texts.append((time.strftime("%Y-%m-%d  %a", lt).upper(), (w - 236, h - 32), 0.42, sc(col, 0.8), 1))
        blink = int(now * 1.5) % 2 == 0
        texts.append(("[ SYS ONLINE ]" if blink else "[            ]", (36, 52), 0.42, col, 1))
        texts.append(("HOLO-INTERFACE v2.0", (36, 72), 0.36, sc(col, 0.7), 1))
