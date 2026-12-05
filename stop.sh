#!/usr/bin/env bash
# Stop Holo-Draw
for p in $(pgrep -f "[.]venv/bin/uvicorn app:app"); do kill "$p"; done
sleep 2
for p in $(pgrep -f "[.]venv/bin/uvicorn app:app"); do kill -9 "$p"; done
echo stopped
