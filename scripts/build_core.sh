#!/bin/bash
# Build the onboard core inside WSL (or on a Jetson) and run its tests.
# Usage: bash scripts/build_core.sh [build_dir]
set -e
SRC="$(cd "$(dirname "$0")/../core" && pwd)"
BUILD="${1:-$HOME/sagline-build}"
export PATH=/usr/local/cuda/bin:$PATH
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release >/dev/null
cmake --build "$BUILD" 2>&1 | grep -E "error|warning: unused|FAILED|Linking" || true
cmake --build "$BUILD" >/dev/null
cd "$BUILD" && ctest --output-on-failure
