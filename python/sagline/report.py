"""Turn one onboard run into what a vegetation crew and a GIS team use.

  work_orders.csv / .html   trees ranked P1 (act now) to P3, one row each
  sagline.geojson           trees, poles and spans in WGS84 for GIS tools
  sagline.kml               the same for Google Earth
  side_<tree>.svg           side view of each P1/P2 tree under its span:
                            survey wire, hot-day wire, blowout wire

Usage:
  python -m sagline.report --run out/test/5135_54435 --stream data/streams/5135_54435.sls --out reports/5135_54435
"""

from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

PRIORITY_TEXT = {1: "P1 act now", 2: "P2 inside clearance", 3: "P3 watch: growth or fall", 4: "P4 clear"}


def load_run(run: Path) -> dict:
    spans = json.loads((run / "spans.json").read_text())
    trees = json.loads((run / "trees.json").read_text())["trees"]
    timing = json.loads((run / "timing.json").read_text())
    health = {}
    if (run / "health.json").exists():  # from python -m sagline.health
        health = {r["tree_id"]: r for r in json.loads((run / "health.json").read_text())["trees"]}
    return {"spans": spans, "trees": trees, "timing": timing, "health": health}


def fmt(v, digits=2) -> str:
    return "" if v is None else f"{v:.{digits}f}"


# ------------------------------------------------------------------ curves

def catenary_drop(a: float, S: float, h: float, u: np.ndarray) -> np.ndarray:
    """Distance below the chord of a catenary through (0, 0) and (S, h)."""
    uv = S / 2 - a * np.arcsinh(h / (2 * a * np.sinh(S / (2 * a))))
    z = a * (np.cosh((u - uv) / a) - np.cosh(-uv / a))
    return h * u / S - z


def survey_curve(c: dict, S: float, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    f = c["fit"]
    z = f["z0"] + f["a"] * (np.cosh((u - f["u0"]) / f["a"]) - 1)
    za, zb = (f["z0"] + f["a"] * (np.cosh((x - f["u0"]) / f["a"]) - 1) for x in (0.0, S))
    drop = za + (zb - za) * u / S - z
    return f["v0"] + f["v1"] * u + f["tan_swing"] * drop, z


def state_curve(c: dict, S: float, u: np.ndarray, kind: str, type_name: str, side: float = 1.0):
    """Hot-day or blowout position of a conductor for one candidate type.

    As in the onboard code, sideways it starts from the surveyed curve."""
    cand = next((k for k in c["candidates"] if k["type"] == type_name), None)
    if cand is None or not c["physics"]:
        return None
    za, zb = c["attach_z_a"], c["attach_z_b"]
    chord = za + (zb - za) * u / S
    a = cand["a_hot_m"] if kind == "hot" else cand["a_blowout_m"]
    d = catenary_drop(a, S, zb - za, u)
    th = 0.0 if kind == "hot" else np.radians(cand["swing_deg"])
    v_survey, _ = survey_curve(c, S, u)
    return v_survey + side * d * np.sin(th), chord - d * np.cos(th)


# ------------------------------------------------------------------ outputs

def unseen_gap(t: dict, spans: dict) -> float | None:
    """How far along the span the tree's closest point lies from the part of
    its conductor that was actually seen (m); beyond it the curve is extrapolated."""
    s = next((s for s in spans.get("spans", []) if s["span_id"] == t["span_id"]), None)
    c = next((c for c in s["conductors"] if c["id"] == t["conductor_id"]), None) if s else None
    if c is None or not c.get("fit") or not t.get("closest_point"):
        return None
    f, p = s["frame"], t["closest_point"]
    u = (p["x"] - f["ax"]) * f["ex"] + (p["y"] - f["ay"]) * f["ey"]
    return round(max(c["fit"]["u_min"] - u, u - c["fit"]["u_max"], 0.0), 1)


def work_orders(trees: list[dict], health: dict | None = None, spans: dict | None = None) -> list[dict]:
    rows, health, spans = [], health or {}, spans or {}
    for t in sorted(trees, key=lambda t: (t["priority"], t["clearance_m"]["worst"] or 1e9)):
        if t["priority"] > 3:
            continue
        c = t["clearance_m"]
        rows.append({
            "priority": t["priority"], "risk": t["risk"], "tree_id": t["tree_id"],
            "lat": t["top"].get("lat"), "lon": t["top"].get("lon"),
            "easting": t["top"]["easting"], "northing": t["top"]["northing"],
            "height_m": t["height_m"], "survey_clearance_m": c["survey"], "hot_day_clearance_m": c["hot_day"],
            "blowout_clearance_m": c["blowout"], "worst_clearance_m": c["worst"],
            "worst_case_conductor": t["hot_day_conductor"] or t["blowout_conductor"],
            "fall_margin_m": t["fall_margin_m"], "span_id": t["span_id"],
            "worst_case_incomplete": t.get("worst_case_incomplete", t["survey_state_only"]),
            "near_unmodelled_wire": t.get("near_unmodelled_wire", False), "reported_after_scan_s": t["latency_s"],
            "vigour": health.get(t["tree_id"], {}).get("flag", ""), "ndre_z": health.get(t["tree_id"], {}).get("ndre_z"),
            "wire_unseen_m": unseen_gap(t, spans),
        })
    return rows


def write_csv(rows: list[dict], path: Path) -> None:
    with open(path, "w", newline="") as fh:
        if not rows:
            fh.write("no trees at P1-P3\n")
            return
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_html(rows: list[dict], run: dict, tile: str, path: Path, images: dict[int, str]) -> None:
    t = run["timing"]
    counts = {p: sum(1 for r in rows if r["priority"] == p) for p in (1, 2, 3)}
    head = ["Priority", "Risk", "Tree", "Lat", "Lon", "Height m", "Survey m", "Hot day m", "Blowout m",
            "Worst m", "Conductor", "Fall margin m", "Span", "Notes"]
    body = []
    for r in rows:
        note = "; ".join(x for x in [
            "hot-day sag unknown: nearest wire not between two found poles or too sparse to fit" if r["worst_case_incomplete"] else "",
            "near wire with no fitted curve (distance to its points)" if r["near_unmodelled_wire"] else "",
            f"wire not seen within {r['wire_unseen_m']:.0f} m of the closest point: its curve is extrapolated there"
            if (r["wire_unseen_m"] or 0) > 2 else "",
            (f"{r['vigour']} in the multispectral image" + (", and it can fall onto the wire" if (r["fall_margin_m"] or -1) > 0 else ""))
            if r["vigour"] else ""] if x)
        img = images.get(r["tree_id"])
        cells = [PRIORITY_TEXT[r["priority"]], r["risk"], r["tree_id"], fmt(r["lat"], 6), fmt(r["lon"], 6),
                 fmt(r["height_m"], 1), fmt(r["survey_clearance_m"]), fmt(r["hot_day_clearance_m"]),
                 fmt(r["blowout_clearance_m"]), fmt(r["worst_clearance_m"]), r["worst_case_conductor"] or "",
                 fmt(r["fall_margin_m"], 1), r["span_id"], note]
        row = "".join(f"<td>{html.escape(str(c))}</td>" for c in cells)
        body.append(f"<tr>{row}</tr>")
        if img:
            body.append(f'<tr><td colspan="{len(head)}"><img src="{img}" alt="side view of tree {r["tree_id"]}"></td></tr>')
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>Sagline work orders {html.escape(tile)}</title>
<style>
body {{ font-family: "Times New Roman", serif; color: #000; background: #fff; margin: 2em; }}
h1 {{ font-size: 1.4em; border-bottom: 2px solid #000; padding-bottom: .2em; }}
table {{ border-collapse: collapse; font-size: .9em; }}
th, td {{ border: 1px solid #000; padding: .25em .5em; text-align: left; vertical-align: top; }}
th {{ background: #eee; }}
img {{ max-width: 100%; }}
p.note {{ font-size: .9em; }}
</style></head><body>
<h1>Sagline vegetation work orders, tile {html.escape(tile)}</h1>
<p>P1: {counts[1]} &nbsp; P2: {counts[2]} &nbsp; P3: {counts[3]} &nbsp;
Points: {t["points"]:,} &nbsp; Device: {html.escape(t["device"])} &nbsp;
Median time from scan to report: {fmt(t["report_latency_median_s"], 1)} s</p>
<p class="note">Clearances are the shortest distance from the tree to the conductor: as surveyed, on the
hot day (conductor at its maximum operating temperature), and in the blowout wind. The conductor type
is not known from the air; the worst plausible type is used and named. Where the nearest wire was not
hung between two found poles, or was too sparse to fit a curve, only its surveyed position is known and
the note says so: on a hot day that wire hangs lower than shown.</p>
<table><tr>{"".join(f"<th>{h}</th>" for h in head)}</tr>
{chr(10).join(body)}
</table></body></html>
"""
    path.write_text(doc, encoding="utf-8")


def lonlat(p: dict) -> list[float] | None:
    return [round(p["lon"], 7), round(p["lat"], 7)] if p.get("lat") is not None else None


def write_geojson(run: dict, path: Path) -> None:
    feats = []
    for s in run["spans"]["supports"]:
        if lonlat(s["at"]):
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": lonlat(s["at"])},
                          "properties": {"kind": "pole", "id": s["id"], "height_m": s["height_m"]}})
    for sp in run["spans"]["spans"]:
        a, b = lonlat(sp["end_a"]), lonlat(sp["end_b"])
        if a and b:
            feats.append({"type": "Feature", "geometry": {"type": "LineString", "coordinates": [a, b]},
                          "properties": {"kind": "span", "id": sp["span_id"], "length_m": sp["length_m"],
                                         "conductors": len(sp["conductors"]), "partial": sp["partial"]}})
    for t in run["trees"]:
        if lonlat(t["top"]):
            c = t["clearance_m"]
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": lonlat(t["top"])},
                          "properties": {"kind": "tree", "id": t["tree_id"], "priority": t["priority"],
                                         "risk": t["risk"], "height_m": t["height_m"], "survey_m": c["survey"],
                                         "hot_day_m": c["hot_day"], "blowout_m": c["blowout"], "worst_m": c["worst"]}})
    path.write_text(json.dumps({"type": "FeatureCollection", "features": feats}))


def write_kml(run: dict, path: Path) -> None:
    colors = {1: "ff0000ff", 2: "ff0080ff", 3: "ff00ffff"}  # aabbggrr: red, orange, yellow
    out = ['<?xml version="1.0" encoding="UTF-8"?>', '<kml xmlns="http://www.opengis.net/kml/2.2"><Document>',
           "<name>Sagline</name>"]
    for p, col in colors.items():
        out.append(f'<Style id="p{p}"><IconStyle><color>{col}</color></IconStyle></Style>')
    out.append('<Style id="span"><LineStyle><color>ff000000</color><width>2</width></LineStyle></Style>')
    for sp in run["spans"]["spans"]:
        a, b = lonlat(sp["end_a"]), lonlat(sp["end_b"])
        if a and b:
            out.append(f"<Placemark><name>span {sp['span_id']}</name><styleUrl>#span</styleUrl><LineString>"
                       f"<coordinates>{a[0]},{a[1]},0 {b[0]},{b[1]},0</coordinates></LineString></Placemark>")
    for t in run["trees"]:
        if t["priority"] > 3 or not lonlat(t["top"]):
            continue
        ll = lonlat(t["top"])
        c = t["clearance_m"]
        desc = (f"{PRIORITY_TEXT[t['priority']]}, {t['risk']}; height {fmt(t['height_m'], 1)} m; "
                f"survey {fmt(c['survey'])} m, hot day {fmt(c['hot_day'])} m, blowout {fmt(c['blowout'])} m")
        out.append(f"<Placemark><name>tree {t['tree_id']} P{t['priority']}</name>"
                   f"<description>{escape(desc)}</description><styleUrl>#p{t['priority']}</styleUrl>"
                   f"<Point><coordinates>{ll[0]},{ll[1]},0</coordinates></Point></Placemark>")
    out.append("</Document></kml>")
    path.write_text("\n".join(out), encoding="utf-8")


def svg_panel(pts, lines, marks, x0, y0, w, h, xr, zr, xlabel) -> str:
    """One plot box: pts [(x, z, colour)], lines [(xs, zs, colour, dash)], marks [(x, z, colour, shape)]."""
    sx = lambda v: x0 + (v - xr[0]) / (xr[1] - xr[0]) * w  # noqa: E731
    sz = lambda v: y0 + h - (v - zr[0]) / (zr[1] - zr[0]) * h  # noqa: E731
    out = [f'<rect x="{x0}" y="{y0}" width="{w}" height="{h}" fill="none" stroke="#000"/>']
    for x, z, col in pts:
        out.append(f'<rect x="{sx(x):.1f}" y="{sz(z):.1f}" width="1.6" height="1.6" fill="{col}"/>')
    for xs, zs, col, dash in lines:
        d = " ".join(f"{sx(a):.1f},{sz(b):.1f}" for a, b in zip(xs, zs) if xr[0] <= a <= xr[1])
        out.append(f'<polyline points="{d}" fill="none" stroke="{col}" stroke-width="1.4"'
                   + (' stroke-dasharray="5 3"' if dash else "") + "/>")
    for x, z, col, shape in marks:
        X, Z = sx(x), sz(z)
        out.append(f'<circle cx="{X:.1f}" cy="{Z:.1f}" r="4" fill="{col}"/>' if shape == "o" else
                   f'<rect x="{X - 4:.1f}" y="{Z - 4:.1f}" width="8" height="8" fill="{col}"/>' if shape == "s" else
                   f'<path d="M{X:.1f} {Z - 5:.1f} L{X + 5:.1f} {Z + 4:.1f} L{X - 5:.1f} {Z + 4:.1f} Z" fill="{col}"/>')
    for i in range(5):  # ticks
        v = xr[0] + i * (xr[1] - xr[0]) / 4
        out.append(f'<text x="{sx(v):.1f}" y="{y0 + h + 14}" text-anchor="middle">{v:.0f}</text>')
        zv = zr[0] + i * (zr[1] - zr[0]) / 4
        out.append(f'<text x="{x0 - 4}" y="{sz(zv) + 4:.1f}" text-anchor="end">{zv:.0f}</text>')
    out.append(f'<text x="{x0 + w / 2}" y="{y0 + h + 30}" text-anchor="middle">{escape(xlabel)}</text>')
    return "".join(out)


def side_views(run: dict, stream: Path, labels: Path, out: Path, max_points: int = 5000) -> dict[int, str]:
    """An SVG per P1/P2 tree: the span seen from the side, and a cut across it at the closest point."""
    from .evaluate import read_labels
    from .stream import read_stream

    flagged = [t for t in run["trees"] if t["priority"] <= 2 and t["span_id"] >= 0]
    if not flagged:
        return {}
    _, rec = read_stream(stream)
    lab = read_labels(labels)
    x, y, z = rec["x"].astype(np.float64), rec["y"].astype(np.float64), rec["z"].astype(np.float64)
    spans = {s["span_id"]: s for s in run["spans"]["spans"]}
    rng = np.random.default_rng(1)
    made = {}
    for t in flagged:
        sp = spans.get(t["span_id"])
        if sp is None:
            continue
        f, S = sp["frame"], sp["frame"]["S"]
        cp = t["closest_point"]
        ucl = (cp["x"] - f["ax"]) * f["ex"] + (cp["y"] - f["ay"]) * f["ey"]
        vcl = -(cp["x"] - f["ax"]) * f["ey"] + (cp["y"] - f["ay"]) * f["ex"]
        box = (np.abs(x - cp["x"]) < S + 20) & (np.abs(y - cp["y"]) < S + 20)
        idx = np.flatnonzero(box)
        dx, dy = x[idx] - f["ax"], y[idx] - f["ay"]
        u, v = dx * f["ex"] + dy * f["ey"], -dx * f["ey"] + dy * f["ex"]
        cls, tree, zz = lab["cls"][idx], lab["tree"][idx], z[idx]
        colour = np.where(tree == t["tree_id"], "#2e6b2e", np.where(cls == 2, "#000", "#b5b5b5"))
        prof = np.flatnonzero((u > -5) & (u < S + 5) & (np.abs(v - vcl) < 8) & (cls != 0))
        cut = np.flatnonzero((np.abs(u - ucl) < 3) & (np.abs(v - vcl) < 15) & (cls != 0))
        pick = lambda a: a if len(a) <= max_points else rng.choice(a, max_points, replace=False)  # noqa: E731
        prof, cut = pick(prof), pick(cut)
        uu = np.linspace(0, S, 300)
        lines, marks = [], []
        for c in sp["conductors"]:
            sv, sz = survey_curve(c, S, uu)
            lines.append((uu, sz, "#000", False))
            k = int(np.argmin(np.abs(uu - ucl)))
            survey_mark = (sv[k], sz[k], "#000", "o")
            hot = state_curve(c, S, uu, "hot", t["hot_day_conductor"]) if t["hot_day_conductor"] else None
            if hot is not None:
                lines.append((uu, hot[1], "#c4161c", True))
                marks.append((hot[0][k], hot[1][k], "#c4161c", "s"))
            for side in (1, -1):
                bl = state_curve(c, S, uu, "blow", t["blowout_conductor"], side) if t["blowout_conductor"] else None
                if bl is not None:
                    marks.append((bl[0][k], bl[1][k], "#1d5fc4", "^"))
            marks.append(survey_mark)  # last, so it sits on top
        zs = np.concatenate([zz[prof], zz[cut]]) if len(prof) + len(cut) else np.array([0.0, 1.0])
        zr = (float(np.floor(zs.min())), float(np.ceil(max(zs.max(), max(m[1] for m in marks) if marks else 0) + 1)))
        left = svg_panel([(u[i], zz[i], colour[i]) for i in prof], lines, [], 50, 34, 640, 300, (-5, S + 5), zr,
                         "along the span (m)")
        right = svg_panel([(v[i], zz[i], colour[i]) for i in cut], [], marks, 760, 34, 260, 300,
                          (vcl - 15, vcl + 15), zr, "across the span (m)")
        c = t["clearance_m"]
        title = (f"Tree {t['tree_id']}, P{t['priority']} {t['risk']}: survey {fmt(c['survey'])} m, "
                 f"hot day {fmt(c['hot_day'])} m, blowout {fmt(c['blowout'])} m")
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 400" font-family="Times New Roman, serif" '
               f'font-size="12"><rect width="1040" height="400" fill="#fff"/>'
               f'<text x="50" y="20" font-size="15">{escape(title)}</text>{left}{right}'
               f'<line x1="{50 + (ucl + 5) / (S + 10) * 640:.1f}" y1="34" x2="{50 + (ucl + 5) / (S + 10) * 640:.1f}" '
               f'y2="334" stroke="#888" stroke-dasharray="2 3"/>'
               f'<text x="50" y="392">Black: conductor as surveyed (circle in the cut). Red dashed: hot day (square). '
               f'Blue: blowout wind, either side (triangle). Green: this tree. Grey: other points.</text></svg>')
        name = f"side_{t['tree_id']}.svg"
        (out / name).write_text(svg, encoding="utf-8")
        made[t["tree_id"]] = name
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--stream", type=Path, help="the .sls the run read; needed for side views")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    run = load_run(args.run)
    tile = args.run.name
    rows = work_orders(run["trees"], run["health"], run["spans"])
    images = {}
    if args.stream and (args.run / "labels.bin").exists():
        images = side_views(run, args.stream, args.run / "labels.bin", args.out)
    write_csv(rows, args.out / "work_orders.csv")
    write_html(rows, run, tile, args.out / "work_orders.html", images)
    write_geojson(run, args.out / "sagline.geojson")
    write_kml(run, args.out / "sagline.kml")
    print(f"{tile}: {len(rows)} work orders, {len(images)} side views -> {args.out}")


if __name__ == "__main__":
    main()
