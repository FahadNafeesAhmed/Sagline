#!/bin/bash
# Build the onboard core inside WSL (or on a Jetson) and run its tests.
# Usage: bash scripts/build_core.sh [build_dir]
# SAGLINE_CUDA_ARCH picks the GPU targets: "87;120" (default: Jetson Orin and
# RTX 50), "120" for a quicker laptop-only build, "87" on the Jetson itself.
set -e
SRC="$(cd "$(dirname "$0")/../core" && pwd)"
BUILD="${1:-$HOME/sagline-build}"
ARCH="${SAGLINE_CUDA_ARCH:-87;120}"
export PATH=/usr/local/cuda/bin:$PATH
cmake -S "$SRC" -B "$BUILD" -G Ninja -DCMAKE_BUILD_TYPE=Release "-DCMAKE_CUDA_ARCHITECTURES=$ARCH" >/dev/null
start=$(date +%s)
cmake --build "$BUILD" 2>&1 | grep -E "error|warning: unused|FAILED|Linking" || true
cmake --build "$BUILD" >/dev/null
echo "build took $(( $(date +%s) - start )) s for CUDA architectures $ARCH"
cd "$BUILD" && ctest --output-on-failure
