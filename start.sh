#!/usr/bin/env bash
# Start Holo-Draw (camera + J.A.R.V.I.S. + hand mouse) and open it in the browser.
cd "/home/evalley/.openclaw/workspace/finger-draw"
PORT=${PORT:-8765}
if curl -s -m 2 "http://127.0.0.1:$PORT/status" >/dev/null; then
  echo "Holo-Draw already running on port $PORT"
else
  nohup "/home/evalley/.local/bin/uv" run uvicorn app:app --host 127.0.0.1 --port "$PORT" > "/home/evalley/.openclaw/workspace/finger-draw/server.log" 2>&1 &
  for i in $(seq 1 40); do curl -s -m 1 "http://127.0.0.1:$PORT/status" >/dev/null && break; sleep 0.5; done
fi
(command -v brave >/dev/null && brave --new-window "http://localhost:$PORT" || xdg-open "http://localhost:$PORT") >/dev/null 2>&1 &
