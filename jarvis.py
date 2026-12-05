"""J.A.R.V.I.S. voice link: browser audio -> local Whisper STT -> OpenClaw agent -> spoken reply.

The agent turn runs through the OpenClaw CLI in a dedicated session (agent:<id>:jarvis), so the agent
can act on this computer with its normal tools and approvals.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import threading
import time
from collections import deque

AGENT_ID = os.getenv("JARVIS_AGENT", "evalley007")
SESSION_KEY = os.getenv("JARVIS_SESSION", f"agent:{AGENT_ID}:jarvis")
STT_MODEL = os.getenv("JARVIS_STT_MODEL", "small")
TIMEOUT = int(os.getenv("JARVIS_TIMEOUT", "600"))
PREFIX = ("[Voice command spoken to the Holo-Draw J.A.R.V.I.S. interface on this computer "
          "(speech-to-text, may contain recognition errors). Carry it out on this machine with your tools. "
          "Reply in 1-3 short spoken sentences, plain text, no markdown or links.]\n")


def extract_reply(stdout: str) -> str:
    """Best-effort extraction of the agent's final text from `openclaw agent --json` output."""
    try:
        data = json.loads(stdout)
    except Exception:  # noqa: BLE001
        # maybe several JSON lines / plain text
        for line in reversed(stdout.strip().splitlines()):
            try:
                data = json.loads(line)
                break
            except Exception:  # noqa: BLE001
                continue
        else:
            return stdout.strip()[-1500:]
    if isinstance(data, dict) and data.get("ok") is False:
        err = data.get("error")
        raise RuntimeError(err.get("message") if isinstance(err, dict) else str(err))

    texts: list[str] = []

    def walk(o, key=""):
        if isinstance(o, dict):
            for k in ("payloads", "messages", "outputs"):
                if isinstance(o.get(k), list):
                    for it in o[k]:
                        walk(it, k)
            for k in ("finalText", "reply", "text", "outputText", "content"):
                v = o.get(k)
                if isinstance(v, str) and v.strip():
                    texts.append(v.strip())
                    return
            for k, v in o.items():
                if k not in ("payloads", "messages", "outputs") and isinstance(v, (dict, list)):
                    walk(v, k)
        elif isinstance(o, list):
            for it in o:
                walk(it, key)

    walk(data)
    texts = [t for t in texts if not t.startswith("[Voice command")]
    return texts[-1] if texts else json.dumps(data)[:600]


class Jarvis:
    def __init__(self, on_event=None):
        self.lock = threading.Lock()
        self.state = "idle"          # idle | loading | transcribing | thinking | reply | error
        self.heard = ""
        self.reply = ""
        self.error = ""
        self.seq = 0                 # bumps on every new reply/error (browser speaks it once)
        self.history: deque = deque(maxlen=20)
        self._model = None
        self._busy = False
        self.on_event = on_event or (lambda kind: None)
        self.cli = shutil.which("openclaw")
        threading.Thread(target=self._load, daemon=True).start()   # warm up STT

    # -- STT --------------------------------------------------------------------------------
    def _load(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel
        self._model = WhisperModel(STT_MODEL, device="cpu", compute_type="int8")
        return self._model

    def transcribe(self, audio: bytes, suffix: str = ".webm") -> str:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as f:
            f.write(audio)
            f.flush()
            segs, _info = self._load().transcribe(f.name, beam_size=1, vad_filter=True)
            return " ".join(s.text.strip() for s in segs).strip()

    # -- pipeline ---------------------------------------------------------------------------
    def _set(self, **kw):
        with self.lock:
            for k, v in kw.items():
                setattr(self, k, v)

    def submit_audio(self, audio: bytes, suffix: str = ".webm") -> bool:
        return self._start(lambda: self._run(audio=audio, suffix=suffix))

    def submit_text(self, text: str) -> bool:
        return self._start(lambda: self._run(text=text))

    def _start(self, fn) -> bool:
        with self.lock:
            if self._busy:
                return False
            self._busy = True
        threading.Thread(target=fn, daemon=True).start()
        return True

    def _run(self, audio: bytes | None = None, suffix: str = ".webm", text: str | None = None):
        try:
            if audio is not None:
                self._set(state="transcribing", heard="", reply="", error="")
                text = self.transcribe(audio, suffix)
                if not text:
                    self._finish(error="I didn't catch that.")
                    return
            text = (text or "").strip()
            self._set(state="thinking", heard=text, reply="", error="")
            self.on_event("jarvis_think")
            reply = self.ask(text)
            self.history.append({"t": time.time(), "you": text, "jarvis": reply})
            self._finish(reply=reply)
        except Exception as ex:  # noqa: BLE001
            self._finish(error=str(ex)[:400])

    def _finish(self, reply: str = "", error: str = ""):
        with self.lock:
            self.state = "error" if error else "reply"
            self.reply, self.error = reply, error
            self.seq += 1
            self._busy = False
        self.on_event("jarvis_error" if error else "jarvis_reply")

    def ask(self, text: str) -> str:
        if not self.cli:
            raise RuntimeError("openclaw CLI not found on PATH")
        cmd = [self.cli, "agent", "--agent", AGENT_ID, "--session-key", SESSION_KEY,
               "--message", PREFIX + text, "--json"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT)
        out = p.stdout.strip()
        if "lose inter-session attribution" in (out + p.stderr):
            raise RuntimeError("Agent link blocked: this server was started by the agent itself. "
                               "Start Holo-Draw from the app launcher (or ./start.sh in a terminal).")
        if not out:
            raise RuntimeError((p.stderr.strip() or f"agent exited {p.returncode}")[-400:])
        return extract_reply(out)

    def status(self) -> dict:
        with self.lock:
            return {"state": self.state, "heard": self.heard, "reply": self.reply, "error": self.error,
                    "seq": self.seq, "busy": self._busy, "stt_ready": self._model is not None}
