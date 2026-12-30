#!/bin/sh
# Starts Lunelight. Usage: ./start.sh [SETTINGS.json]   (default: lunelight.json, which may be missing)
# Stop it with Ctrl+C.
set -e

# The server needs to run from this folder, so make the path of the settings file absolute first.
settings=${1:-}
if [ -n "$settings" ]; then
    [ -f "$settings" ] || { echo "Settings file not found: $settings" >&2; exit 1; }
    settings=$(cd "$(dirname "$settings")" && pwd)/$(basename "$settings")
fi
cd "$(dirname "$0")"
settings=${settings:-lunelight.json}

# setting KEY DEFAULT
setting() { plutil -extract "$1" raw -o - "$settings" 2>/dev/null || echo "$2"; }
port=$(setting port 8080)
weights=$(setting weights models/lunelight/lunelight.bin)

# A second copy would not fit into memory.
if pgrep -x lunelight >/dev/null; then
    echo "Lunelight is already running."
    exit 0
fi
if lsof -nP -iTCP:"$port" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Another program already uses port $port. Set a different \"port\" in lunelight.json." >&2
    exit 1
fi
if [ ! -f "$weights" ]; then
    echo "Weight file not found: $weights (CLAUDE.md describes how to make it)" >&2
    exit 1
fi
if [ ! -x build/release/lunelight ] || [ ! -f build/release/lunelight.metallib ]; then
    echo "Building Lunelight first..."
    cmake --preset release
    cmake --build --preset release
fi

echo "Starting Lunelight. Statistics, settings and SillyTavern's API URL: http://127.0.0.1:$port"
exec ./build/release/lunelight "$settings"
