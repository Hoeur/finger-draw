#!/usr/bin/env bash
# One-time setup: let your user create the virtual "hand mouse" device (/dev/uinput).
# Grants access only to the logged-in desktop user (uaccess), like game controllers / Steam Input.
set -e
echo 'KERNEL=="uinput", SUBSYSTEM=="misc", OPTIONS+="static_node=uinput", TAG+="uaccess"' \
  | sudo tee /etc/udev/rules.d/60-holodraw-uinput.rules >/dev/null
sudo modprobe uinput
sudo udevadm control --reload-rules
sudo udevadm trigger --name-match=uinput
sudo setfacl -m "u:$USER:rw" /dev/uinput   # apply immediately for this session
ls -l /dev/uinput; getfacl -p /dev/uinput 2>/dev/null | grep "$USER" && echo "✅ Hand mouse ready - toggle MOUSE in Holo-Draw"
