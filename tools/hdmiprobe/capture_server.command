#!/bin/bash
# Double-click (or `open`) on the Mac so the server runs inside Terminal, which can be granted camera access.
cd "$(dirname "$0")" || exit 1
exec /opt/homebrew/bin/python3 capture_server.py "$@"
