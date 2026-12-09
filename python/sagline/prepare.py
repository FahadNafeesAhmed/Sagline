"""Turn a labelled LiDAR tile into a scanner feed (.sls) plus a hidden answer key.

DALES 2 tiles have no flight times, return numbers or scan angles, so the
order the scanner would have measured the points in is simulated:

1. The aircraft flies a straight line along the power-line route. A real
   corridor flight plan follows the utility's line map; here the route is
   the main direction of the labelled wires (a stand-in for that map).
2. The VUX-120 scans in three tilted planes (nadir, forward, backward,
   "NFB"). A forward line hits the ground ahead of the aircraft, a backward
   line behind it, by altitude * tan(tilt), about 21 m at 120 m height.
   Each point is given one of the three lines at random, which sets where
   the aircraft was when the point was measured.
3. Time = aircraft position / speed (Trinity cruise, 27.8 m/s).

Usage:
    python -m sagline.prepare --config configs/dales2.cfg --out data/streams \
        data/dales2/test/5135_54435.laz [...]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import laspy
import numpy as np

from . import classes
from .config import load_config
from .stream import (FLAG_ORDER_SIMULATED, RECORD, StreamHeader, read_stream,
                     write_stream)


def tile_origin(tile_id: str, scale: float) -> tuple[float, float]:
    """DALES tile names are 'EEEE_NNNNN' in hundreds of metres (UTM 10N)."""
    e, n = tile_id.split("_")
    return float(e) * scale, float(n) * scale


def route_direction(xy: np.ndarray) -> np.ndarray:
    """Main direction of a set of 2-D points (first principal axis)."""
    if len(xy) < 10:
        return np.array([1.0, 0.0])
    c = xy - xy.mean(axis=0)
    _, vecs = np.linalg.eigh(c.T @ c)
    d = vecs[:, -1]
    if d[0] < 0 or (d[0] == 0 and d[1] < 0):
        d = -d
    return d / np.linalg.norm(d)


def simulate_scan_order(xy, route_dir, route_origin, cfg, rng):
    """Return acquisition times (s) for each point, per the NFB model above."""
    along = (xy - route_origin) @ route_dir
    cross = (xy - route_origin) @ np.array([-route_dir[1], route_dir[0]])
    lead = cfg["flight.altitude_agl_m"] * np.tan(np.radians(cfg["scanner.nfb_tilt_deg"]))
    line_kind = rng.integers(0, 3, size=len(xy))            # 0 nadir, 1 forward, 2 backward
    offset = np.choose(line_kind, [0.0, lead, -lead])
    aircraft_pos = along - offset                             # where the plane was
    t = (aircraft_pos - aircraft_pos.min()) / cfg["flight.speed_mps"]
    # inside one scan line the beam sweeps across track; 400 lines/s
    sweep = (cross - cross.min()) / max(np.ptp(cross), 1e-6) / 400.0
    return (t + sweep).astype(np.float64)


def prepare_dales2_tile(laz_path: Path, out_dir: Path, cfg: dict) -> dict:
    tile_id = laz_path.stem
    las = laspy.read(laz_path)
    xyz = np.column_stack([np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)])
    dales_cls = np.asarray(las.classification).astype(np.uint8)
    instance = np.asarray(las["instance"]).astype(np.uint32)
    sag_cls = classes.dales2_to_sagline(dales_cls)

    wires = sag_cls == classes.WIRE
    route_dir = route_direction(xyz[wires, :2])
    route_origin = xyz[:, :2].mean(axis=0)

    rng = np.random.default_rng(cfg["sim.seed"])
    t = simulate_scan_order(xyz[:, :2], route_dir, route_origin, cfg, rng)
    order = np.argsort(t, kind="stable")

    rec = np.empty(len(order), dtype=RECORD)
    rec["x"], rec["y"], rec["z"] = (xyz[order, i].astype(np.float32) for i in range(3))
    rec["t"] = t[order].astype(np.float32)
    rec["intensity"] = np.asarray(las.intensity)[order]
    rec["ret"] = 0          # DALES 2 stores no return numbers
    rec["nret"] = 0

    ox, oy = tile_origin(tile_id, cfg["map.tile_origin_scale"])
    header = StreamHeader(
        n_points=len(rec), origin=(ox, oy, 0.0), epsg=int(cfg["map.epsg"]),
        flags=FLAG_ORDER_SIMULATED, route_dir=tuple(map(float, route_dir)),
        route_origin=tuple(map(float, route_origin)),
        speed_mps=float(cfg["flight.speed_mps"]), duration_s=float(rec["t"][-1]), tile_id=tile_id,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    write_stream(out_dir / f"{tile_id}.sls", header, rec)
    np.savez_compressed(
        out_dir / f"{tile_id}.gt.npz",
        sagline_class=sag_cls[order], source_class=dales_cls[order], instance=instance[order],
    )
    area = np.ptp(xyz[:, 0]) * np.ptp(xyz[:, 1])
    meta = {
        "tile_id": tile_id, "source": str(laz_path), "dataset": "DALES 2",
        "points": int(len(rec)), "density_pts_m2": round(len(rec) / area, 1),
        "duration_s": round(float(rec["t"][-1]), 2),
        "mean_rate_pts_s": round(len(rec) / float(rec["t"][-1]), 0),
        "route_dir": [round(float(v), 5) for v in route_dir],
        "origin_utm": [ox, oy], "epsg": int(cfg["map.epsg"]),
        "order": "simulated NFB scan order (DALES 2 has no flight times)",
        "class_points": {classes.NAMES[c]: int((sag_cls == c).sum()) for c in range(classes.NUM_CLASSES)},
    }
    (out_dir / f"{tile_id}.json").write_text(json.dumps(meta, indent=2))
    # read back to prove the file is valid
    h2, r2 = read_stream(out_dir / f"{tile_id}.sls")
    assert h2.n_points == len(rec) and np.array_equal(r2["x"], rec["x"])
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("tiles", nargs="+", type=Path)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    for laz in args.tiles:
        meta = prepare_dales2_tile(laz, args.out, cfg)
        print(f"{meta['tile_id']}: {meta['points']:,} pts, {meta['density_pts_m2']} pts/m2, "
              f"{meta['duration_s']} s of flight, wires {meta['class_points']['wire']:,}")


if __name__ == "__main__":
    main()
