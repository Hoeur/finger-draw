import json

from gestures import HandState, synthetic_hand
from interaction import Interaction, Settings
from jarvis import extract_reply
from strokes import StrokeStore


def _ia():
    return Interaction(StrokeStore(), Settings(), 1280, 720)


def test_mouse_button_toggles_and_blocks_drawing():
    ia = _ia()
    ia.press("mouse", 0.0)
    assert ia.settings.mouse
    assert ("mouse_on", None) in list(ia.events)
    t = 0.0
    for _ in range(12):
        t += 0.033
        ia.update([("Right", synthetic_hand("point", 640, 400))], t)
    assert ia.mode.startswith("mouse")
    assert ia.store.current is None and len(ia.store) == 0


def test_palm_hold_exits_mouse_mode():
    ia = _ia()
    ia.set_mouse(True)
    t = 0.0
    for _ in range(60):
        t += 0.033
        ia.update([("Right", synthetic_hand("palm", 640, 400))], t)
    assert not ia.settings.mouse
    assert ("mouse_off", None) in list(ia.events)


def test_jarvis_button_emits_listen():
    ia = _ia()
    ia.press("jarvis", 0.0)
    assert ("jarvis_listen", None) in list(ia.events)


def test_extract_reply_shapes():
    assert extract_reply(json.dumps({"result": {"payloads": [{"text": "Opening YouTube."}]}})) == "Opening YouTube."
    assert extract_reply("plain text reply") == "plain text reply"
