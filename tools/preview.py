"""Render a synthetic HUD frame (fake landmarks + strokes) without a camera, and time the renderer.

uv run python tools/preview.py [out.png]
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gestures import synthetic_hand  # noqa: E402
from hud import HoloRenderer, export_image  # noqa: E402
from interaction import Interaction, Settings  # noqa: E402
from strokes import StrokeStore  # noqa: E402

W, H = 1280, 720
out = Path(sys.argv[1] if len(sys.argv) > 1 else "preview.png")

# fake "room" background
rng = np.random.default_rng(3)
bg = np.zeros((H, W, 3), np.uint8)
for i in range(H):
    bg[i] = (60 + i * 0.08, 70 + i * 0.05, 85)
cv2.rectangle(bg, (900, 200), (1180, 650), (40, 55, 75), -1)
cv2.rectangle(bg, (80, 380), (420, 700), (70, 80, 95), -1)
bg = cv2.add(bg, rng.integers(0, 12, bg.shape, dtype=np.uint8))

store, settings = StrokeStore(), Settings(color="cyan", thickness=6, snap=True)
ia = Interaction(store, settings, W, H)

# freehand squiggle (cyan), a circle -> ring (gold), a line (magenta), a wave (lime)
t = np.linspace(0, 1, 80)
store.begin((200, 250), "cyan", 6)
for x in t:
    store.extend((200 + 320 * x, 250 + 60 * np.sin(x * 9)))
store.end(snap=False)
a = np.linspace(0, 2 * np.pi * 0.98, 70)
store.begin((0, 0), "gold", 7)
store.current = [(640 + 110 * np.cos(v), 330 + 110 * np.sin(v)) for v in a]
st = store.end(snap=True)
print("circle snapped to:", st.kind)
store.begin((0, 0), "magenta", 5)
store.current = [(250 + 4 * i, 520 - 1.2 * i + rng.normal(0, 1)) for i in range(60)]
st = store.end(snap=True)
print("line snapped to:", st.kind)
store.begin((0, 0), "lime", 5)
store.current = [(820 + 3 * i, 470 + 40 * np.sin(i / 6)) for i in range(40)]
store.end(snap=False)

# right hand pointing/drawing a live stroke, left hand open palm (clear hold in progress)
now = 100.0
for i in range(6):
    ia.update([("Right", synthetic_hand("point", 960 + i * 4, 470, 115, -12))], now)
    now += 1 / 30
store.current = [(1000 + 3 * i, 300 + 25 * np.sin(i / 5)) for i in range(30)]
store.current_style = ("cyan", 6)

r = HoloRenderer(W, H)
stats = {"fps": 30.0, "camera_fps": 30.0, "detect_fps": 29.5, "process_ms": 9.8}
# warm up particles
for _ in range(15):
    r.render(bg.copy(), ia, stats, now, 1 / 30)
    now += 1 / 30
r.show_toast("SHAPE LOCKED: RING", now)
frame = r.render(bg.copy(), ia, stats, now, 1 / 30)
cv2.imwrite(str(out), frame)

# second preview: two-hand scale + palm hold
ia2 = Interaction(store, settings, W, H)
for i in range(8):
    ia2.update([("Left", synthetic_hand("pinch", 380 - i * 6, 520, 110, 15)),
                ("Right", synthetic_hand("pinch", 900 + i * 6, 520, 110, -15))], now)
    now += 1 / 30
f2 = r.render(bg.copy(), ia2, stats, now, 1 / 30)
cv2.imwrite(str(out.with_name(out.stem + "-twohand.png")), f2)
store.undo()

ia3 = Interaction(store, settings, W, H)
for i in range(10):
    ia3.update([("Right", synthetic_hand("palm", 640, 450, 130))], now)
    now += 1 / 30
f3 = r.render(bg.copy(), ia3, stats, now, 1 / 30)
cv2.imwrite(str(out.with_name(out.stem + "-palm.png")), f3)

cv2.imwrite(str(out.with_name(out.stem + "-export.png")), export_image(store.strokes, W, H, 1.0, "dark"))
cv2.imwrite(str(out.with_name(out.stem + "-export-alpha.png")), export_image(store.strokes, W, H, 1.0, "transparent"))

# timing: render + jpeg on a static scene, and with stroke-layer invalidation every frame
for label, invalidate in (("render (cached strokes)", False), ("render (strokes dirty)", True)):
    ts = []
    for _ in range(60):
        if invalidate:
            store.version += 1
        f = bg.copy()
        t0 = time.perf_counter()
        f = r.render(f, ia, stats, now, 1 / 30)
        cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 80])
        ts.append((time.perf_counter() - t0) * 1000)
        now += 1 / 30
    print(f"{label}: mean {np.mean(ts):.1f} ms  p95 {np.percentile(ts, 95):.1f} ms  (incl. jpeg)")
print("wrote", out)
