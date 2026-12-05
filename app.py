"""Finger Draw — JARVIS-style holographic air drawing.

FastAPI front-end for engine.Engine (camera + MediaPipe + holographic renderer).
Run:  uv run uvicorn app:app --host 0.0.0.0 --port 8765
"""
from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from fastapi import Body, FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse

from engine import Engine
from interaction import PALETTE, resolve_color

ROOT = Path(__file__).parent
engine: Engine | None = None


@asynccontextmanager
async def lifespan(_app):
    global engine
    engine = Engine()
    yield
    engine.stop()


app = FastAPI(title="Finger Draw — Holo HUD", lifespan=lifespan)


def mjpeg():
    seen = -1
    while engine.running:
        with engine.frame_cond:
            engine.frame_cond.wait_for(lambda: engine.frame_seq != seen or not engine.running, timeout=1.0)
            f, seq = engine.frame_jpg, engine.frame_seq
        if f is None or seq == seen:
            continue
        seen = seq
        yield b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: " + str(len(f)).encode() + b"\r\n\r\n" + f + b"\r\n"


@app.get("/video")
def video():
    return StreamingResponse(mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame",
                             headers={"Cache-Control": "no-cache, no-store"})


@app.get("/frame.jpg")
def frame():
    if engine.frame_jpg is None:
        return JSONResponse({"error": "no frame yet"}, 503)
    return Response(engine.frame_jpg, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.post("/clear")
def clear():
    engine.action("clear")
    return {"ok": True}


@app.post("/undo")
def undo():
    engine.action("undo")
    return {"ok": True, "strokes": len(engine.store)}


@app.post("/redo")
def redo():
    engine.action("redo")
    return {"ok": True, "strokes": len(engine.store)}


@app.post("/color/{name}")
def set_color(name: str):
    c = resolve_color(name)
    if not c:
        return JSONResponse({"error": f"use one of {list(PALETTE)}"}, 400)
    engine.update_settings({"color": c})
    return {"color": c}


@app.post("/thickness/{px}")
def set_thickness(px: int):
    engine.update_settings({"thickness": px})
    return {"thickness": engine.settings.thickness}


@app.get("/settings")
def get_settings():
    return engine.settings.to_dict()


@app.post("/settings")
def post_settings(body: dict = Body(...)):
    errors = engine.update_settings(body)
    out = {"settings": engine.settings.to_dict()}
    if errors:
        out["errors"] = errors
        return JSONResponse(out, 400)
    return out


@app.get("/snapshot")
def snapshot(bg: str = "dark"):
    img = engine.export("transparent" if bg == "transparent" else "dark")
    ok, png = cv2.imencode(".png", img)
    name = time.strftime("holo-%Y%m%d-%H%M%S.png")
    return Response(png.tobytes(), media_type="image/png",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


@app.post("/save")
def save():
    path = engine.save_snapshot()
    with engine.lock:
        engine._emit("save")
    return {"path": path}


@app.get("/status")
def status():
    return engine.status()


@app.websocket("/ws")
async def ws(sock: WebSocket):
    await sock.accept()
    try:
        while True:
            await sock.send_json(engine.status())
            await asyncio.sleep(0.07)  # ~14 Hz: low latency for sound cues
    except (WebSocketDisconnect, RuntimeError):
        pass


@app.get("/", response_class=HTMLResponse)
def index():
    return (ROOT / "static" / "index.html").read_text()

# ---------------- J.A.R.V.I.S. voice link + desktop mouse ----------------
from fastapi import Request  # noqa: E402
import subprocess as _sp  # noqa: E402
import shutil as _sh  # noqa: E402


@app.post("/jarvis/audio")
async def jarvis_audio(request: Request):
    data = await request.body()
    if len(data) < 800:
        return JSONResponse({"error": "audio too short"}, 400)
    ctype = request.headers.get("content-type", "")
    suffix = ".ogg" if "ogg" in ctype else ".mp4" if "mp4" in ctype else ".wav" if "wav" in ctype else ".webm"
    ok = engine.jarvis.submit_audio(data, suffix)
    return {"accepted": ok} if ok else JSONResponse({"error": "busy"}, 409)


@app.post("/jarvis/text")
async def jarvis_text(request: Request):
    body = await request.json()
    text = str(body.get("text", "")).strip()
    if not text:
        return JSONResponse({"error": "empty"}, 400)
    ok = engine.jarvis.submit_text(text)
    return {"accepted": ok} if ok else JSONResponse({"error": "busy"}, 409)


@app.post("/jarvis/listen")
def jarvis_listen():
    with engine.lock:
        engine._emit("jarvis_listen")
    return {"ok": True}


@app.post("/jarvis/say")
async def jarvis_say(request: Request):
    """Server-side TTS fallback (speech-dispatcher) when the browser has no voices."""
    text = str((await request.json()).get("text", ""))[:600]
    exe = _sh.which("spd-say")
    if not exe or not text:
        return JSONResponse({"error": "no tts"}, 503)
    _sp.Popen([exe, "-r", "-10", "-p", "-20", text])
    return {"ok": True}


@app.get("/jarvis/history")
def jarvis_history():
    return list(engine.jarvis.history)


@app.post("/mouse/{state}")
def mouse_toggle(state: str):
    with engine.lock:
        on = state in ("on", "1", "true")
        if on:
            _ = engine.mouse.available   # surface permission errors immediately
        engine.ia.set_mouse(on)
    return {"mouse": engine.settings.mouse, **engine.mouse.status()}
