# Finger Draw — HOLO-DRAW MK-2 (JARVIS-style)

Draw in the air with your finger on a live webcam feed, styled like an Iron-Man / J.A.R.V.I.S. holographic
interface. FastAPI + OpenCV + MediaPipe Tasks (HandLandmarker), CPU only, 1280×720 @ 30 fps.

## Run
```bash
uv run uvicorn app:app --host 0.0.0.0 --port 8765
```
Open http://localhost:8765. Env: `CAMERA_INDEX` (default 0).

## Features
- **Holographic render:** neon strokes with a hot core and two-scale additive bloom, cool-tinted vignette,
  soft scanlines, a sweep line and slight flicker.
- **Neon palette:** cyan (default), blue, magenta, gold (arc-reactor), lime, red, white.
  The old names still work: green→lime, yellow→gold, purple→magenta.
- **Vector strokes:** strokes are stored as point lists, so you can undo/redo, drag and scale them. Fingertip
  input is smoothed with a One Euro filter and drawn as anti-aliased sub-pixel polylines.
- **HUD:** glowing hand skeleton, a rotating targeting reticle at the fingertip, corner brackets, a grid,
  side rulers, readouts (mode, color, width, objects, FPS, camera/detection FPS, process ms) and a clock.
- **Air buttons** along the top edge: the 7 colors plus UNDO, REDO, CLEAR, SNAP and SAVE. Hover with your
  fingertip, then pinch to click. Buttons highlight on hover and flash when clicked.
- **Two hands:** pinch with both hands to scale and rotate the whole drawing.
- **Particles:** a sparkle trail while drawing, a dissolve with a shockwave on clear and a burst on shape snap.
- **Shape snap** (toggle): a rough closed circle becomes a rotating holographic ring, and a roughly straight
  stroke becomes a line.
- **Web UI:** dark glassmorphism layout (Orbitron/Rajdhani fonts with system fallback) with live telemetry
  over a WebSocket (falls back to polling), plus controls and a gesture legend.
  Keys: Ctrl+Z / Ctrl+Y, Del, H (HUD), S (snap).

## Gestures (with debounce + hysteresis)
| Gesture | Action |
|---|---|
| ☝️ index only | draw (no ink inside the toolbar band) |
| ✌️ index + middle | hover / pen up |
| 🤏 pinch | grab and drag the nearest stroke (within 70 px), or the whole drawing; over a button = air-click |
| 🤏🤏 both hands pinch | scale + rotate the drawing |
| 🖐️ open palm, hold 0.5 s | clear (progress ring, then dissolve) |
| ✊ fist, hold 0.5 s | undo (once per hold) |

## API
| Method | Path | |
|---|---|---|
| GET | `/` | web UI |
| GET | `/video` | MJPEG stream |
| GET | `/frame.jpg` | latest single frame |
| GET | `/status` | mode, fps, camera_fps, detect_fps, process_ms, strokes, hands, settings… |
| WS | `/ws` | status pushed every 250 ms |
| POST | `/clear`, `/undo`, `/redo` | edit history |
| POST | `/color/{name}` | cyan, blue, magenta, gold, lime, red, white (+ aliases) |
| POST | `/thickness/{px}` | 1–40 |
| GET/POST | `/settings` | JSON `{color, thickness, glow 0–2.5, hud, snap, mirror, scanlines}` (partial updates ok) |
| GET | `/snapshot[?bg=transparent]` | PNG of the drawing with glow (dark bg, or RGBA) |
| POST | `/save` | write PNG to `snapshots/` (same as the SAVE air-button) |

## Layout
- `app.py`: FastAPI routes, MJPEG and WebSocket
- `engine.py`: camera grab thread, async MediaPipe (LIVE_STREAM), render loop
- `interaction.py`: gesture → action state machine, settings, palette, air-buttons (pure logic, testable)
- `gestures.py`: landmark features, classifier, debounce, synthetic hands
- `strokes.py`: vector strokes, undo/redo, transforms, shape snap
- `filters.py`: One Euro filter
- `hud.py`: holographic renderer (bloom, HUD, particles, export)
- `static/index.html`: web UI
- `tools/preview.py`: renders synthetic HUD frames without a camera and times the renderer

## Performance notes
- Camera: `CAP_V4L2` + MJPG + 30 fps. Do **not** set `CAP_PROP_BUFFERSIZE`, because it halves the fps.
- Detection runs asynchronously (MediaPipe `LIVE_STREAM`) on a 640×360 copy, so its ~20 ms never blocks rendering.
- Bloom runs at 1/4 and 1/8 resolution. The stroke layer is only re-rasterized when the strokes change.
  Full-frame compositing uses only cv2 ops, with no numpy boolean masks.
- Measured: render 30 fps, camera 30 fps, detection ~29 fps, process ~15–20 ms/frame.

## Tests
```bash
uv run python -m pytest -q
uv run python tools/preview.py /tmp/preview.png   # synthetic HUD preview + render timing
```

## Sound FX
Synthesized in the browser with the Web Audio API (no audio files). The server publishes a cue feed
(`sfx_seq` + recent `sfx` `[seq, kind]` pairs in `/status` and `/ws`); the page plays new cues:
`lock` (hand acquired), `lost`, `draw_start` + drawing hum, `draw_end`, `click` (air/toolbar buttons),
`grab`, `snapped` (shape snap), `cleared`/`dissolve`, `undone`, `save`.
Browsers require one click/keypress before audio can play. Toggle in the AUDIO card or press `M`; volume is remembered.

## J.A.R.V.I.S. voice agent
Pinch the **JARVIS** air-button, press **Space**, or click **🎙 TALK**, then speak; it auto-sends after a short pause.
Audio is transcribed locally with faster-whisper (`small`, CPU int8), then sent to the OpenClaw agent
(`openclaw agent --agent evalley007 --session-key agent:evalley007:jarvis --json`). The reply shows over the video and is
spoken (browser voices, falling back to `spd-say`). You can also type commands. Env: `JARVIS_AGENT`, `JARVIS_SESSION`,
`JARVIS_STT_MODEL`, `JARVIS_TIMEOUT`. Endpoints: `POST /jarvis/audio`, `POST /jarvis/text {text}`, `POST /jarvis/listen`,
`GET /jarvis/history`.
Start the server yourself (launcher / `./start.sh`): a server launched from inside an agent's own exec is refused by OpenClaw.

## Hand mouse
Toggle **MOUSE** (air-button, web page, or `POST /mouse/on|off`). Uses a virtual uinput absolute pointer (Wayland + X11).
One-time setup: `./setup-mouse.sh` (sudo; adds a udev `uaccess` rule for /dev/uinput).
☝️ move · 🤏 quick = left click · 🤏 + move = drag · 🤏 hold ¾ s = right click · ✌️ move up/down = scroll · ✊ freeze cursor ·
🖐️ hold 1 s = leave mouse mode. The middle ~65% of the camera view maps to the whole screen.

## Launch
`./start.sh` (or the "Holo-Draw J.A.R.V.I.S." app / desktop icon) · `./stop.sh`
