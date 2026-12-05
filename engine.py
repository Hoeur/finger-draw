"""Camera capture + async hand detection + holographic render loop.

Threads:
  grab    : cv2 V4L2 MJPG 1280x720@30 reader, keeps only the newest frame
  render  : per camera frame -> mirror, submit to MediaPipe (LIVE_STREAM, async), apply the newest
            hand result to the interaction state, render HUD, JPEG-encode
  mediapipe's own worker runs detection in parallel, so its ~20 ms never blocks the render loop.
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

from hud import HoloRenderer, export_image
from interaction import Interaction, Settings
from strokes import StrokeStore

ROOT = Path(__file__).parent
MODEL = ROOT / "models" / "hand_landmarker.task"
SNAP_DIR = ROOT / "snapshots"
CAMERA = int(os.getenv("CAMERA_INDEX", "0"))
W, H = 1280, 720


class Rate:
    """Events per second over a sliding window."""

    def __init__(self, window: float = 1.0):
        self.window = window
        self.ts: deque = deque()

    def tick(self, now: float | None = None):
        now = time.monotonic() if now is None else now
        self.ts.append(now)
        while self.ts and now - self.ts[0] > self.window:
            self.ts.popleft()

    @property
    def value(self) -> float:
        now = time.monotonic()
        while self.ts and now - self.ts[0] > self.window:
            self.ts.popleft()
        if len(self.ts) < 2:
            return 0.0
        return (len(self.ts) - 1) / max(self.ts[-1] - self.ts[0], 1e-3)


class Engine:
    def __init__(self, camera: int = CAMERA):
        self.camera = camera
        self.lock = threading.RLock()
        self.settings = Settings()
        self.store = StrokeStore()
        self.ia = Interaction(self.store, self.settings, W, H)
        self.renderer = HoloRenderer(W, H)
        self.frame_jpg: bytes | None = None
        self.frame_seq = 0
        self.frame_cond = threading.Condition()
        self.running = True
        self.cam_rate, self.render_rate, self.det_rate = Rate(), Rate(), Rate()
        self.proc_ms = 0.0
        self.camera_ok = False
        self.size = (W, H)
        self._result = None
        self._result_seq = 0
        self._applied_seq = 0
        self.last_save: str | None = None
        # sound-effect feed for the browser: (seq, kind) pairs, newest last
        self.sfx: deque = deque(maxlen=24)
        self.sfx_seq = 0
        self._sfx_prev = {"mode": "no hand", "hands": 0, "flash": {}}
        from jarvis import Jarvis
        from mouse import MouseController
        self.mouse = MouseController()
        self.jarvis = Jarvis(on_event=self._emit_locked)
        self.thread = threading.Thread(target=self._loop, daemon=True, name="render")
        self.thread.start()

    # -- public API (called from HTTP threads) ---------------------------------------------------
    def stats(self) -> dict:
        return {
            "fps": round(self.render_rate.value, 1),
            "camera_fps": round(self.cam_rate.value, 1),
            "detect_fps": round(self.det_rate.value, 1),
            "process_ms": round(self.proc_ms, 1),
        }

    def _emit_locked(self, kind: str):
        with self.lock:
            self._emit(kind)

    def _emit(self, kind: str):
        self.sfx_seq += 1
        self.sfx.append((self.sfx_seq, kind))

    def _diff_sfx(self):
        """Derive UI sound cues from state transitions (called under lock, once per frame)."""
        ia, prev = self.ia, self._sfx_prev
        hands = len(ia.hands)
        t = time.monotonic()
        # debounce lock/lost so tracking flicker doesn't spam chirps
        if hands:
            prev["seen"] = t
            if not prev.get("locked"):
                prev["locked"] = True
                self._emit("lock")      # hand acquired
        elif prev.get("locked") and t - prev.get("seen", 0) > 0.8:
            prev["locked"] = False
            self._emit("lost")
        if ia.mode != prev["mode"]:
            m = ia.mode
            if m == "draw":
                self._emit("draw_start")
            elif prev["mode"] == "draw":
                self._emit("draw_end")
            if m.startswith("grab") or m == "scale/rotate":
                self._emit("grab")
        for name, t in ia.flash.items():
            if prev["flash"].get(name) != t:
                self._emit("click")
        prev.update(mode=ia.mode, hands=hands, flash=dict(ia.flash))

    def status(self) -> dict:
        with self.lock:
            ia = self.ia
            return {
                "mode": ia.mode, "color": self.settings.color, "thickness": self.settings.thickness,
                **self.stats(),
                "strokes": len(self.store), "can_undo": bool(self.store.undo_stack),
                "can_redo": bool(self.store.redo_stack), "hands": len(ia.hands),
                "gestures": {k: h.gesture for k, h in ia.hands.items()},
                "hover": ia.hover, "hold": round(ia.hold_progress, 2),
                "camera_ok": self.camera_ok, "resolution": list(self.size),
                "settings": self.settings.to_dict(), "last_save": self.last_save,
                "sfx_seq": self.sfx_seq, "sfx": list(self.sfx),
                "mouse": self.mouse.status(), "jarvis": self.jarvis.status(),
            }

    def action(self, name: str):
        with self.lock:
            self.ia.press(name, time.monotonic())

    def update_settings(self, d: dict) -> dict:
        with self.lock:
            return self.settings.update(d)

    def export(self, bg: str = "dark") -> np.ndarray:
        with self.lock:
            strokes = [s.copy() for s in self.store.strokes]
            glow = self.settings.glow
        return export_image(strokes, W, H, glow, bg)

    def save_snapshot(self) -> str:
        SNAP_DIR.mkdir(exist_ok=True)
        path = SNAP_DIR / time.strftime("holo-%Y%m%d-%H%M%S.png")
        cv2.imwrite(str(path), self.export("dark"))
        self.last_save = str(path)
        return str(path)

    def stop(self):
        self.running = False
        with self.frame_cond:
            self.frame_cond.notify_all()

    # -- internals -------------------------------------------------------------------------------
    def _on_result(self, result, image, ts_ms):
        self._result = result
        self._result_seq += 1
        self.det_rate.tick()

    def _observations(self, result, w, h):
        obs = []
        for i, lms in enumerate(result.hand_landmarks):
            pts = np.array([(l.x * w, l.y * h, l.z * w) for l in lms], np.float32)
            label = result.handedness[i][0].category_name if result.handedness and i < len(result.handedness) else f"h{i}"
            obs.append((label, pts))
        return obs

    def _open_camera(self):
        cap = cv2.VideoCapture(self.camera, cv2.CAP_V4L2)
        # MJPG is required for 720p@30 on most USB webcams; raw YUYV caps at ~10 fps.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, W)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, H)
        cap.set(cv2.CAP_PROP_FPS, 30)
        # NOTE: do not set CAP_PROP_BUFFERSIZE: with V4L2 it halves the frame rate.
        return cap

    def _loop(self):
        cap = self._open_camera()
        landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL)),
            running_mode=vision.RunningMode.LIVE_STREAM, num_hands=2,
            min_hand_detection_confidence=0.6, min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5, result_callback=self._on_result))
        latest = {"frame": None, "seq": 0}
        cond = threading.Condition()

        def grab():
            fails = 0
            while self.running:
                ok, f = cap.read()
                if not ok:
                    fails += 1
                    self.camera_ok = False
                    time.sleep(0.05)
                    continue
                fails = 0
                self.camera_ok = True
                self.cam_rate.tick()
                with cond:
                    latest["frame"], latest["seq"] = f, latest["seq"] + 1
                    cond.notify()

        threading.Thread(target=grab, daemon=True, name="grab").start()
        t0 = time.monotonic()
        last_ts = -1
        seen = 0
        last = time.monotonic()
        while self.running:
            with cond:
                cond.wait_for(lambda: latest["seq"] != seen or not self.running, timeout=1)
                if latest["seq"] == seen:
                    continue
                frame, seen = latest["frame"], latest["seq"]
            tp = time.perf_counter()
            now = time.monotonic()
            dt = min(now - last, 0.1)
            last = now
            if frame.shape[1] != W or frame.shape[0] != H:
                frame = cv2.resize(frame, (W, H))
            if self.settings.mirror:
                frame = cv2.flip(frame, 1)
            # submit detection asynchronously on a 640-wide copy
            small = cv2.cvtColor(cv2.resize(frame, (640, 360), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            ts = int((now - t0) * 1000)
            if ts > last_ts:
                last_ts = ts
                landmarker.detect_async(mp.Image(image_format=mp.ImageFormat.SRGB, data=small), ts)
            with self.lock:
                if self._result_seq != self._applied_seq:
                    self._applied_seq = self._result_seq
                    self.ia.update(self._observations(self._result, W, H), now)
                    hand = self.ia.hands.get(self.ia.primary) if self.ia.primary else None
                    if self.settings.mouse and hand is not None and self.ia.mode.startswith("mouse"):
                        try:
                            self.mouse.update(hand, W, H, now)
                        except Exception as ex:  # noqa: BLE001
                            self.mouse.error = str(ex)
                    elif self.mouse.pinch is not None or self.mouse.state not in ("idle", "unavailable"):
                        self.mouse.release(now)
                while self.ia.events:
                    kind, payload = self.ia.events.popleft()
                    self._emit(kind)
                    if kind == "save":
                        try:
                            p = self.save_snapshot()
                            self.renderer.handle_event("toast", "SAVED " + Path(p).name, now, self.settings)
                        except Exception as e:  # noqa: BLE001
                            self.renderer.handle_event("toast", f"SAVE FAILED: {e}", now, self.settings)
                    else:
                        self.renderer.handle_event(kind, payload, now, self.settings)
                self._diff_sfx()
                out = self.renderer.render(frame, self.ia, self.stats(), now, dt)
            ok, jpg = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                with self.frame_cond:
                    self.frame_jpg = jpg.tobytes()
                    self.frame_seq += 1
                    self.frame_cond.notify_all()
            self.render_rate.tick()
            self.proc_ms = 0.9 * self.proc_ms + 0.1 * (time.perf_counter() - tp) * 1000
        cap.release()
        landmarker.close()
