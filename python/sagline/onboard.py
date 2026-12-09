"""Run the C++/CUDA onboard programs and read what they write.

The core is built inside WSL (or natively on a Jetson). From Windows this
module calls it through `wsl`, turning C:\\ paths into /mnt/c/ paths.
Set SAGLINE_BUILD to the build folder and SAGLINE_WSL_DISTRO to the distro.
"""

from __future__ import annotations

import json
import os
import platform
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np

BUILD_DIR = os.environ.get("SAGLINE_BUILD", "/root/sagline-build")
WSL_DISTRO = os.environ.get("SAGLINE_WSL_DISTRO", "Ubuntu")
ON_WINDOWS = platform.system() == "Windows"

# Must match feature_names() in core/src/mlp.cpp.
_SHAPE = ["lin", "pla", "sca", "zshare", "dirz", "spread", "logn"]
FEATURE_NAMES = (["hag", "log_n", "zrange", "intensity"]
                 + [f"{s}_{f}" for s in "ABC" for f in _SHAPE]
                 + ["gap_below", "col_above", "col_log_count", "B_occupancy", "dz_B", "dz_C"])
NUM_FEATURES = len(FEATURE_NAMES)
assert NUM_FEATURES == 31


def to_linux_path(p: str | Path) -> str:
    p = Path(p).resolve()
    if not ON_WINDOWS:
        return str(p)
    drive = p.drive.rstrip(":").lower()
    return f"/mnt/{drive}{p.as_posix()[len(p.drive):]}"


def run_tool(name: str, args: list[str], timeout: float = 3600) -> str:
    cmd = [f"{BUILD_DIR}/{name}", *args]
    if ON_WINDOWS:
        cmd = ["wsl", "-d", WSL_DISTRO, "-u", "root", "--", *cmd]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if r.returncode != 0:
        raise RuntimeError(f"{name} failed (exit {r.returncode}): {r.stderr.strip()}")
    return r.stdout


def run_features(stream: Path, config: Path, out: Path, model: Path | None = None,
                 device: str = "gpu", repeat: int = 1) -> dict:
    """Ground filter + voxel classifier over a whole tile; returns the timing summary."""
    args = ["--stream", to_linux_path(stream), "--config", to_linux_path(config),
            "--out", to_linux_path(out), "--device", device, "--repeat", str(repeat)]
    if model is not None:
        args += ["--model", to_linux_path(model)]
    return json.loads(run_tool("sagline_features", args).strip().splitlines()[-1])


@dataclass
class FeatureFile:
    features: np.ndarray    # (n_voxels, 31) float32
    voxel: np.ndarray       # (n_points,) int32, -1 = ground
    hag: np.ndarray         # (n_points,) float32
    cls: np.ndarray         # (n_points,) uint8, 255 when no model
    voxel_cls: np.ndarray   # (n_voxels,) uint8
    voxel_conf: np.ndarray  # (n_voxels,) float32
    voxel_xyz: np.ndarray   # (n_voxels, 3) float32
    has_model: bool


def read_features(path: str | Path) -> FeatureFile:
    path = Path(path)
    with path.open("rb") as f:
        magic, version, n, nv, nf, has, _ = struct.unpack("<4sIQIIII", f.read(32))
    if magic != b"SFEA" or version != 1:
        raise ValueError(f"{path}: not a Sagline feature file")
    if nf != NUM_FEATURES:
        raise ValueError(f"{path}: {nf} features, expected {NUM_FEATURES}")
    parts = [("features", np.float32, nv * nf), ("voxel", np.int32, n), ("hag", np.float32, n),
             ("cls", np.uint8, n), ("voxel_cls", np.uint8, nv), ("voxel_conf", np.float32, nv),
             ("voxel_xyz", np.float32, nv * 3)]
    out, offset = {}, 32
    for name, dtype, count in parts:
        out[name] = np.fromfile(path, dtype=dtype, count=count, offset=offset)
        if out[name].size != count:
            raise ValueError(f"{path}: truncated in {name}")
        offset += count * np.dtype(dtype).itemsize
    out["features"] = out["features"].reshape(nv, nf)
    out["voxel_xyz"] = out["voxel_xyz"].reshape(nv, 3)
    return FeatureFile(has_model=bool(has), **out)
