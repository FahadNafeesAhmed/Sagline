"""Sagline scan stream (.sls): the point feed the onboard core reads.

A real aircraft gets points from the scanner driver in the order they are
measured. This file stores points in that order so the onboard program can
replay a flight. Layout (little endian):

    128-byte header
      0  char[4]  magic "SLS1"
      4  uint32   version (1)
      8  uint64   number of points
     16  float64  origin x, y, z   (map coordinates of the local frame origin)
     40  int32    EPSG code of the map coordinates
     44  uint32   flags: bit0 = return numbers present, bit1 = order simulated
     48  float32  route direction x, y (unit vector, local frame)
     56  float32  route origin x, y (local frame)
     64  float32  aircraft speed used for the time stamps (m/s)
     68  float32  duration (s)
     72  char[32] tile id
    104  reserved (zeros)
    then n records of 20 bytes: float32 x, y, z, t; uint16 intensity;
    uint8 return number; uint8 number of returns.

Ground truth labels are never in this file. They sit in a separate .gt.npz
file in the same point order, so the onboard program cannot see them.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAGIC = b"SLS1"
VERSION = 1
HEADER_SIZE = 128
FLAG_HAS_RETURNS = 1
FLAG_ORDER_SIMULATED = 2

RECORD = np.dtype([
    ("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("t", "<f4"),
    ("intensity", "<u2"), ("ret", "u1"), ("nret", "u1"),
])
assert RECORD.itemsize == 20

_HEADER = struct.Struct("<4sIQdddiIffffff32s")


@dataclass
class StreamHeader:
    n_points: int
    origin: tuple[float, float, float]
    epsg: int
    flags: int
    route_dir: tuple[float, float]
    route_origin: tuple[float, float]
    speed_mps: float
    duration_s: float
    tile_id: str

    def pack(self) -> bytes:
        raw = _HEADER.pack(
            MAGIC, VERSION, self.n_points, *self.origin, self.epsg, self.flags,
            *self.route_dir, *self.route_origin, self.speed_mps, self.duration_s,
            self.tile_id.encode("ascii")[:31].ljust(32, b"\0"),
        )
        return raw.ljust(HEADER_SIZE, b"\0")

    @classmethod
    def unpack(cls, raw: bytes) -> "StreamHeader":
        f = _HEADER.unpack(raw[: _HEADER.size])
        if f[0] != MAGIC or f[1] != VERSION:
            raise ValueError("not a Sagline stream v1 file")
        return cls(
            n_points=f[2], origin=(f[3], f[4], f[5]), epsg=f[6], flags=f[7],
            route_dir=(f[8], f[9]), route_origin=(f[10], f[11]),
            speed_mps=f[12], duration_s=f[13],
            tile_id=f[14].split(b"\0", 1)[0].decode("ascii"),
        )


def write_stream(path: Path, header: StreamHeader, records: np.ndarray) -> None:
    if records.dtype != RECORD:
        raise TypeError("records must use stream.RECORD dtype")
    if len(records) != header.n_points:
        raise ValueError("header point count does not match records")
    path = Path(path)
    with path.open("wb") as fh:
        fh.write(header.pack())
        records.tofile(fh)


def read_stream(path: Path) -> tuple[StreamHeader, np.ndarray]:
    path = Path(path)
    with path.open("rb") as fh:
        header = StreamHeader.unpack(fh.read(HEADER_SIZE))
        records = np.fromfile(fh, dtype=RECORD, count=header.n_points)
    if len(records) != header.n_points:
        raise ValueError(f"{path}: truncated, {len(records)} of {header.n_points} points")
    return header, records
