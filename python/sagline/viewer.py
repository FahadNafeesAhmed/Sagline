"""Build a 3D viewer for one onboard run: OUT/index.html + OUT/scene.bin.

The page draws the classified cloud along the line corridor, every fitted
conductor as surveyed, its hot-day and blowout positions, the poles, and
each P1-P3 tree in its priority colour. It needs no libraries. Serve the
folder (python -m http.server) or open index.html and pick scene.bin.

  python -m sagline.viewer --run out/test/5135_54435 --stream data/streams/5135_54435.sls --out viewer/5135_54435

scene.bin: b"SGLV", u32 json length, JSON (metadata, curves, trees), zero
padding to 4 bytes, int16 xyz[n][3] in cm about a local centre, padding,
u8 tag[n][2] = (class, tree priority 1-3 or 0).
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np

from . import classes
from .evaluate import read_labels
from .report import load_run, state_curve, survey_curve
from .stream import read_stream

TEMPLATE = Path(__file__).with_name("viewer_template.html")
CELL = 2.0  # corridor raster cell (m)


def to_xy(f: dict, u: np.ndarray, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return f["ax"] + u * f["ex"] - v * f["ey"], f["ay"] + u * f["ey"] + v * f["ex"]


def corridor_mask(x: np.ndarray, y: np.ndarray, spans: list[dict], width: float) -> np.ndarray:
    """Points within `width` of any span axis, through a raster of CELL cells."""
    if not spans:
        return np.ones(len(x), bool)
    x0, y0 = x.min(), y.min()
    nx, ny = int((x.max() - x0) / CELL) + 1, int((y.max() - y0) / CELL) + 1
    grid = np.zeros((ny, nx), bool)
    for sp in spans:
        f = sp["frame"]
        u, v = np.meshgrid(np.arange(-width, f["S"] + width, CELL / 2), np.arange(-width, width + 1e-9, CELL / 2))
        gx, gy = to_xy(f, u.ravel(), v.ravel())
        ix, iy = ((gx - x0) / CELL).astype(int), ((gy - y0) / CELL).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        grid[iy[ok], ix[ok]] = True
    return grid[((y - y0) / CELL).astype(int), ((x - x0) / CELL).astype(int)]


def pick_points(cls, prio, corridor, budget: int, rng) -> np.ndarray:
    """Every wire, pole and flagged-tree point; the rest sampled to the budget."""
    must = corridor & ((cls == classes.WIRE) | (cls == classes.SUPPORT) | (prio > 0))
    rest = np.flatnonzero(corridor & ~must & (cls != classes.UNLABELED))
    room = max(0, budget - int(must.sum()))
    # ground counts half: it is the backdrop, not the subject
    w = np.where(cls[rest] == classes.GROUND, 0.5, 1.0)
    rate = min(1.0, room / max(1.0, w.sum()))
    keep = rest[rng.random(len(rest)) < w * rate]
    return np.sort(np.concatenate([np.flatnonzero(must), keep]))


def curves(run: dict, cx: float, cy: float, z0: float) -> list[dict]:
    """Polylines in local metres: k 0 survey, 1 hot day, 2 blowout (both sides)."""
    out = []
    for sp in run["spans"]["spans"]:
        f, S = sp["frame"], sp["frame"]["S"]
        uu = np.linspace(0, S, 48)
        for c in sp["conductors"]:
            lines = [(0, survey_curve(c, S, uu))]
            k = c.get("worst_hot_candidate", -1)
            if c["physics"] and 0 <= k < len(c["candidates"]):
                name = c["candidates"][k]["type"]
                lines.append((1, state_curve(c, S, uu, "hot", name)))
                lines += [(2, state_curve(c, S, uu, "blow", name, side)) for side in (1, -1)]
            for kind, vz in lines:
                if vz is None:
                    continue
                gx, gy = to_xy(f, uu, vz[0])
                p = np.column_stack([gx - cx, gy - cy, vz[1] - z0]).round(2)
                out.append({"k": kind, "span": sp["span_id"], "p": p.ravel().tolist()})
    return out


def build(run_dir: Path, stream: Path, out: Path, budget: int, width: float, seed: int = 7) -> dict:
    run = load_run(run_dir)
    head, rec = read_stream(stream)
    lab = read_labels(run_dir / "labels.bin")
    x, y, z = rec["x"].astype(np.float64), rec["y"].astype(np.float64), rec["z"].astype(np.float64)
    cls = lab["cls"]
    prio_of = {t["tree_id"]: t["priority"] for t in run["trees"] if t["priority"] <= 3}
    tree = lab["tree"]
    prio = np.zeros(len(x), np.uint8)
    for tid, p in prio_of.items():
        prio[tree == tid] = p
    spans = run["spans"]["spans"]
    sel = pick_points(cls, prio, corridor_mask(x, y, spans, width), budget, np.random.default_rng(seed))
    cx, cy = float(np.round(x[sel].mean())), float(np.round(y[sel].mean()))
    z0 = float(np.round(np.percentile(z[sel], 2), 1))
    q = np.column_stack([(x[sel] - cx) * 100, (y[sel] - cy) * 100, (z[sel] - z0) * 100])
    clipped = int(np.sum(np.abs(q) > 32767))
    q = np.clip(np.round(q), -32767, 32767).astype("<i2")
    tags = np.column_stack([np.where(cls[sel] == classes.UNLABELED, classes.OTHER, cls[sel]), prio[sel]]).astype(np.uint8)

    origin = run["spans"].get("origin", [0, 0])
    timing = {k: run["timing"].get(k) for k in ("device", "points", "flight_s", "processing_s", "throughput_pts_s",
                                                  "report_latency_median_s", "keeps_up")}
    trees = []
    for t in sorted(run["trees"], key=lambda t: (t["priority"], t["clearance_m"]["worst"] or 1e9)):
        if t["priority"] > 3:
            continue
        top, c = t["top"], t["clearance_m"]
        trees.append({"id": t["tree_id"], "p": t["priority"], "risk": t["risk"], "h": t["height_m"],
                      "x": round(top["x"] - cx, 2), "y": round(top["y"] - cy, 2), "z": round(top["z"] - z0, 2),
                      "survey": c["survey"], "hot": c["hot_day"], "blow": c["blowout"], "worst": c["worst"],
                      "type": t["hot_day_conductor"] or t["blowout_conductor"] or "",
                      "fall": t["fall_margin_m"], "incomplete": t.get("worst_case_incomplete", t["survey_state_only"])})
    poles = [{"x": round(s["at"]["x"] - cx, 2), "y": round(s["at"]["y"] - cy, 2), "z0": round(s["at"]["z"] - z0, 2),
              "h": s["height_m"]} for s in run["spans"]["supports"]]
    meta = {
        "tile": run["timing"].get("tile", run_dir.name), "n": int(len(sel)), "n_total": int(len(x)), "scale": 0.01,
        "centre_easting": origin[0] + cx, "centre_northing": origin[1] + cy, "z0": z0,
        "epsg": run["spans"].get("epsg"), "corridor_m": width, "clipped": clipped,
        "spans": len(spans), "partial_spans": sum(1 for s in spans if s["partial"]),
        "conductors": sum(len(s["conductors"]) for s in spans), "poles": poles, "trees": trees,
        "lines": curves(run, cx, cy, z0), "timing": timing,
        "counts": {f"P{p}": sum(1 for t in run["trees"] if t["priority"] == p) for p in (1, 2, 3)},
    }
    blob = json.dumps(meta, separators=(",", ":")).encode()
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "scene.bin", "wb") as fh:
        fh.write(b"SGLV" + struct.pack("<I", len(blob)) + blob)
        fh.write(b"\0" * (-(8 + len(blob)) % 4))
        fh.write(q.tobytes())
        fh.write(b"\0" * (-(len(q) * 6) % 4))
        fh.write(tags.tobytes())
    shutil.copyfile(TEMPLATE, out / "index.html")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--stream", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--points", type=int, default=700_000, help="point budget for the page")
    ap.add_argument("--corridor", type=float, default=35.0, help="half-width kept around each span (m)")
    args = ap.parse_args(argv)
    meta = build(args.run, args.stream, args.out, args.points, args.corridor)
    size = (args.out / "scene.bin").stat().st_size / 1e6
    print(f"{meta['tile']}: {meta['n']:,} of {meta['n_total']:,} points, {len(meta['lines'])} curves, "
          f"{len(meta['trees'])} trees P1-P3, scene.bin {size:.1f} MB"
          + (f", {meta['clipped']} coordinates clipped" if meta["clipped"] else ""))


if __name__ == "__main__":
    main()
