import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from filters import OneEuro  # noqa: E402
from gestures import Stabilizer, classify, synthetic_hand  # noqa: E402
from interaction import Interaction, Settings, resolve_color  # noqa: E402
from strokes import Stroke, StrokeStore, snap_shape, transform_stroke  # noqa: E402


# ---------------------------------------------------------------- gestures
@pytest.mark.parametrize("kind", ["point", "two", "pinch", "palm", "fist"])
@pytest.mark.parametrize("angle", [0, -25, 25])
@pytest.mark.parametrize("size", [70, 160])
def test_classify_synthetic(kind, angle, size):
    p = synthetic_hand(kind, 600, 400, size, angle)
    assert classify(p) == kind


def test_pinch_hysteresis():
    p = synthetic_hand("pinch", 600, 400, 120)
    # open the pinch a bit: thumb tip moved so distance ~0.33*size (between ON and OFF thresholds)
    q = p.copy()
    q[4] = q[8] + (0.33 * 120, 0, 0)
    assert classify(q, was_pinching=False) != "pinch"
    assert classify(q, was_pinching=True) == "pinch"


def test_stabilizer_debounce():
    s = Stabilizer()
    for _ in range(3):
        s.update("point")
    assert s.stable == "point"
    s.update("palm")              # single-frame glitch must not switch
    assert s.stable == "point"
    s.update("point")
    for _ in range(3):
        s.update("palm")
    assert s.stable == "point"    # palm needs 4 frames
    s.update("palm")
    assert s.stable == "palm"


def test_one_euro_smooths_jitter():
    f = OneEuro(1.0, 0.0)
    rng = np.random.default_rng(0)
    out = [f(100 + rng.normal(0, 3), i / 30) for i in range(120)]
    assert np.std(out[30:]) < 1.5


# ---------------------------------------------------------------- strokes
def test_undo_redo_and_clear():
    st = StrokeStore()
    for k in range(3):
        st.begin((0, k * 10), "cyan", 5)
        st.extend((50, k * 10))
        st.end()
    assert len(st) == 3
    st.undo()
    assert len(st) == 2
    st.redo()
    assert len(st) == 3
    st.clear()
    assert len(st) == 0
    st.undo()
    assert len(st) == 3
    st.begin((0, 0), "red", 3)
    st.extend((10, 10))
    st.end()
    assert not st.redo_stack          # new action clears redo


def test_transform_and_nearest():
    s = Stroke(np.array([[0, 0], [10, 0]], np.float32), "cyan", 4)
    t = transform_stroke(s, (0, 0), (100, 100), 2.0, math.pi / 2)
    assert np.allclose(t.pts, [[100, 100], [100, 120]], atol=1e-4)
    assert t.thickness == 8
    st = StrokeStore()
    st.strokes = [s, Stroke(np.array([[0, 200], [100, 200]], np.float32), "red", 4)]
    assert st.nearest((50, 195), 20) == 1
    assert st.nearest((500, 500), 20) is None


def test_snap_circle_and_line():
    a = np.linspace(0, 2 * np.pi * 0.97, 60)
    circ = np.stack([300 + 80 * np.cos(a), 300 + 80 * np.sin(a)], 1) + np.random.default_rng(1).normal(0, 2, (60, 2))
    kind, pts = snap_shape(circ)
    assert kind == "ring"
    assert abs(np.linalg.norm(pts[1] - pts[0]) - 80) < 5
    line = np.stack([np.linspace(0, 300, 40), np.linspace(0, 100, 40) + np.random.default_rng(2).normal(0, 1.5, 40)], 1)
    kind, pts = snap_shape(line)
    assert kind == "line" and len(pts) == 2
    squiggle = np.stack([np.linspace(0, 300, 60), 60 * np.sin(np.linspace(0, 12, 60))], 1)
    assert snap_shape(squiggle) is None


# ---------------------------------------------------------------- interaction
def feed(ia, kind, cx, cy, frames, t, size=120, label="Right", dt=1 / 30):
    for _ in range(frames):
        ia.update([(label, synthetic_hand(kind, cx, cy, size))], t)
        t += dt
    return t


def tip_offset(size=120):
    p = synthetic_hand("point", 0, 0, size)
    return p[8][:2]


def test_draw_then_hover_commits_stroke():
    st, s = StrokeStore(), Settings(snap=False)
    ia = Interaction(st, s)
    t = feed(ia, "point", 400, 400, 4, 0.0)
    assert ia.mode == "draw"
    for i in range(20):
        ia.update([("Right", synthetic_hand("point", 400 + i * 10, 400, 120))], t)
        t += 1 / 30
    assert st.current is not None and len(st.current) > 5
    t = feed(ia, "two", 600, 400, 4, t)
    assert ia.mode == "hover"
    assert len(st) == 1 and st.current is None


def test_fist_hold_undo_once():
    st, s = StrokeStore(), Settings(snap=False)
    for k in range(2):
        st.begin((100, 300 + k * 20), "cyan", 5)
        st.extend((300, 300 + k * 20))
        st.end()
    ia = Interaction(st, s)
    t = feed(ia, "fist", 600, 400, 10, 0.0)      # ~0.33 s: holding, not yet fired
    assert len(st) == 2 and ia.hold_kind == "fist"
    t = feed(ia, "fist", 600, 400, 30, t)        # > 0.5 s total
    assert len(st) == 1                          # exactly one undo per hold
    t = feed(ia, "two", 600, 400, 5, t)
    t = feed(ia, "fist", 600, 400, 30, t)
    assert len(st) == 0


def test_palm_hold_clears_with_dissolve_event():
    st, s = StrokeStore(), Settings()
    st.begin((100, 300), "cyan", 5)
    st.extend((300, 300))
    st.end()
    ia = Interaction(st, s)
    feed(ia, "palm", 600, 400, 30, 0.0)
    assert len(st) == 0
    assert any(k == "dissolve" for k, _ in ia.events)


def test_pinch_drag_moves_strokes_and_is_undoable():
    st, s = StrokeStore(), Settings(snap=False)
    st.begin((500, 500), "cyan", 5)
    st.extend((700, 500))
    st.end()
    ia = Interaction(st, s)
    t = feed(ia, "pinch", 600, 600, 3, 0.0)
    assert ia.mode.startswith("grab")
    t = feed(ia, "pinch", 700, 600, 20, t)        # move hand 100 px right
    moved = st.strokes[0].pts[:, 0].mean()
    assert moved > 640
    feed(ia, "two", 700, 600, 5, t)
    st.undo()
    assert abs(st.strokes[0].pts[:, 0].mean() - 600) < 1


def test_air_click_button():
    st, s = StrokeStore(), Settings(color="cyan")
    ia = Interaction(st, s)
    b = next(b for b in ia.buttons if b.name == "magenta")
    # place the pinch point on the button: pinch point ~ index tip
    p = synthetic_hand("pinch", 0, 0, 120)
    off = (p[4][:2] + p[8][:2]) / 2
    cx, cy = b.center[0] - off[0], b.center[1] - off[1]
    feed(ia, "two", cx, cy, 4, 0.0)
    feed(ia, "pinch", cx, cy, 6, 0.2)
    assert s.color == "magenta"
    assert ia.mode == "click"


def test_two_hand_scale():
    st, s = StrokeStore(), Settings(snap=False)
    st.begin((500, 400), "cyan", 5)
    st.extend((700, 400))
    st.end()
    ia = Interaction(st, s)
    t = 0.0
    for i in range(30):
        spread = 100 + i * 5
        ia.update([("Left", synthetic_hand("pinch", 600 - spread, 500, 110)),
                   ("Right", synthetic_hand("pinch", 600 + spread, 500, 110))], t)
        t += 1 / 30
    assert ia.mode == "scale/rotate"
    w = np.ptp(st.strokes[0].pts[:, 0])
    assert w > 300                     # scaled up from 200 px


def test_color_aliases():
    assert resolve_color("green") == "lime"
    assert resolve_color("CYAN") == "cyan"
    assert resolve_color("nope") is None
