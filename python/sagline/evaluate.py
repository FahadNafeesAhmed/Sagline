"""Score an onboard run against the DALES 2 answer key.

The onboard program never sees the answer key (the .gt.npz file). This tool
reads what the program wrote (labels.bin, spans.json, trees.json,
timing.json) and compares it with the key:

  points      precision / recall / IoU per class
  poles       detected supports matched to utility-pole instances (2 m)
  supports    the same against any pole (utility, light, traffic) with true
              power-line wire at its top: DALES calls many such poles "light pole"
  conductors  fitted conductors matched to power-line instances (point IoU 0.5);
              for each match, how far the true wire points sit from the
              fitted curve (the sag-fit error, in cm)
  trees       tree segments matched to tree instances (point IoU 0.5)
  clearance   each tree's survey clearance against the distance from its
              points to the true wire points; whether trees truly within the
              utility clearance were flagged P1/P2
  timing      throughput, lag behind the scanner, time to report

Usage:
  python -m sagline.evaluate --config configs/dales2.cfg --streams data/streams \
      --runs out --report reports/eval_dales2.json 5135_54435 ...
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import classes
from .config import load_config
from .stream import read_stream

POLE_MATCH_M = 2.0
IOU_MATCH = 0.5
MIN_TREE_POINTS = 100
TREE_SCOPE_M = 40.0


# ------------------------------------------------------------------ readers

def read_labels(path: Path) -> dict:
    """labels.bin: "SLAB" u32 version u64 n, u8 cls[n], i32 tree[n], i32 conductor[n], f32 hag[n]."""
    with open(path, "rb") as fh:
        magic, version, n = struct.unpack("<4sIQ", fh.read(16))
        if magic != b"SLAB" or version != 1:
            raise ValueError(f"{path}: not a version 1 labels file")
        cls = np.fromfile(fh, np.uint8, n)
        tree = np.fromfile(fh, np.int32, n)
        cond = np.fromfile(fh, np.int32, n)
        hag = np.fromfile(fh, np.float32, n)
    if len(hag) != n:
        raise ValueError(f"{path}: truncated")
    return {"cls": cls, "tree": tree, "conductor": cond, "hag": hag}


def load_tile(streams: Path, run_dir: Path) -> dict:
    tile = run_dir.name
    _, rec = read_stream(streams / f"{tile}.sls")
    gt = np.load(streams / f"{tile}.gt.npz")
    lab = read_labels(run_dir / "labels.bin")
    if len(lab["cls"]) != len(rec):
        raise ValueError(f"{tile}: labels and stream differ in length")
    return {
        "tile": tile,
        "xyz": np.column_stack([rec["x"], rec["y"], rec["z"]]).astype(np.float64),
        "gt_cls": gt["sagline_class"], "gt_src": gt["source_class"], "gt_inst": gt["instance"].astype(np.int64),
        **lab,
        "spans": json.loads((run_dir / "spans.json").read_text()),
        "trees": json.loads((run_dir / "trees.json").read_text())["trees"],
        "timing": json.loads((run_dir / "timing.json").read_text()),
    }


# ------------------------------------------------------------------ helpers

def ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def instance_overlap(gt_ids: np.ndarray, pred_ids: np.ndarray) -> tuple[dict, dict, list]:
    """Sizes of each gt id (> 0) and pred id (>= 0) and the IoU of every overlapping pair."""
    g_ids, g_n = np.unique(gt_ids[gt_ids > 0], return_counts=True)
    p_ids, p_n = np.unique(pred_ids[pred_ids >= 0], return_counts=True)
    g_size, p_size = dict(zip(g_ids.tolist(), g_n.tolist())), dict(zip(p_ids.tolist(), p_n.tolist()))
    both = (gt_ids > 0) & (pred_ids >= 0)
    key = gt_ids[both] * (1 << 32) + pred_ids[both]
    k, n = np.unique(key, return_counts=True)
    pairs = []
    for kk, nn in zip(k.tolist(), n.tolist()):
        g, p = kk >> 32, kk & 0xFFFFFFFF
        pairs.append((g, p, nn, nn / (g_size[g] + p_size[p] - nn)))
    return g_size, p_size, pairs


def groups(ids: np.ndarray, min_id: int) -> dict[int, np.ndarray]:
    """Point indices of every id >= min_id, from one sort."""
    sel = np.flatnonzero(ids >= min_id)
    order = sel[np.argsort(ids[sel], kind="stable")]
    u, start, cnt = np.unique(ids[order], return_index=True, return_counts=True)
    return {int(k): order[s0:s0 + c] for k, s0, c in zip(u, start, cnt)}


def catenary_z(fit: dict, u: np.ndarray) -> np.ndarray:
    return fit["z0"] + fit["a"] * (np.cosh((u - fit["u0"]) / fit["a"]) - 1.0)


def to_frame(frame: dict, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dx, dy = xy[:, 0] - frame["ax"], xy[:, 1] - frame["ay"]
    return dx * frame["ex"] + dy * frame["ey"], -dx * frame["ey"] + dy * frame["ex"]


def reference_sag(u: np.ndarray, z: np.ndarray, S: float) -> float | None:
    """Sag below the chord of a robust catenary fitted to the true wire points."""
    if len(u) < 20:
        return None
    c = np.polyfit(u, z, 2)
    a0 = 1.0 / max(2 * c[0], 1e-4)
    u00 = -c[1] / (2 * c[0]) if abs(c[0]) > 1e-9 else S / 2
    x0 = [np.log(min(max(a0, 5.0), 1e5)), float(np.clip(u00, -5 * S, 6 * S)), float(np.polyval(c, u00))]

    def resid(p):
        a = np.exp(p[0])
        return p[2] + a * (np.cosh((u - p[1]) / a) - 1.0) - z

    r = least_squares(resid, x0, loss="soft_l1", f_scale=0.1)
    fit = {"a": float(np.exp(r.x[0])), "u0": float(r.x[1]), "z0": float(r.x[2])}
    uu = np.linspace(0, S, 400)
    zc = catenary_z(fit, uu)
    chord = zc[0] + (zc[-1] - zc[0]) * uu / S
    return float(np.max(chord - zc))


# ------------------------------------------------------------------ scores

def score_points(d: dict) -> dict:
    out = {}
    gt, pr = d["gt_cls"], d["cls"]
    valid = gt != classes.UNLABELED
    for k, name in enumerate(classes.NAMES):
        tp = int(np.sum((pr == k) & (gt == k)))
        fp = int(np.sum((pr == k) & (gt != k) & valid))
        fn = int(np.sum((gt == k) & (pr != k)))
        out[name] = {"tp": tp, "fp": fp, "fn": fn, "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
                     "iou": ratio(tp, tp + fp + fn)}
    return out


POLE_CLASSES = (classes.DALES2_UTILITY_POLE, 10, 11)  # utility, light, traffic


def match_points(det: list, truth: list) -> tuple[set, list]:
    """Greedy nearest matching within POLE_MATCH_M; returns matched detection indices and distances."""
    pairs = sorted((np.hypot(px - gx, py - gy), i, j) for i, (px, py) in enumerate(det)
                   for j, (gx, gy) in enumerate(truth))
    used_d, used_g, errs = set(), set(), []
    for dist, i, j in pairs:
        if dist > POLE_MATCH_M:
            break
        if i in used_d or j in used_g:
            continue
        used_d.add(i); used_g.add(j); errs.append(dist)
    return used_d, errs


def wire_carrying_poles(xyz, src, inst, wire_tree, wire_z) -> list:
    """Poles of any kind with at least 10 true power-line points near their top.

    DALES labels many wooden poles that hold distribution wire "light pole";
    for finding spans they are supports all the same."""
    out = []
    for c in POLE_CLASSES:
        for g in np.unique(inst[src == c]):
            m = (inst == g) & (src == c)
            if m.sum() < 5:
                continue
            xy = np.median(xyz[m, :2], axis=0)
            zb, zt = xyz[m, 2].min(), xyz[m, 2].max()
            if wire_tree is None:
                continue
            near = wire_tree.query_ball_point(xy, 3.0)
            wz = wire_z[near] if near else np.empty(0)
            if np.sum((wz >= zb + 0.5 * (zt - zb)) & (wz <= zt + 3.0)) >= 10:
                out.append(xy)
    return out


def score_poles(d: dict) -> dict:
    xyz, src, inst, hag = d["xyz"], d["gt_src"], d["gt_inst"], d["hag"]
    poles = []
    for g in np.unique(inst[src == classes.DALES2_UTILITY_POLE]):
        m = (inst == g) & (src == classes.DALES2_UTILITY_POLE)
        poles.append(np.median(xyz[m, :2], axis=0))
    det = [(s["at"]["x"], s["at"]["y"]) for s in d["spans"]["supports"]]
    used_d, errs = match_points(det, poles)
    matched = len(used_d)
    wmask = src == classes.DALES2_POWERLINE
    wire_tree = cKDTree(xyz[wmask, :2]) if wmask.any() else None
    carriers = wire_carrying_poles(xyz, src, inst, wire_tree, xyz[wmask, 2])
    used_c, _ = match_points(det, carriers)
    # what the unmatched detections actually are: the most common true class around them
    high = np.flatnonzero(np.nan_to_num(hag, nan=0.0) >= 2.0)
    tree = cKDTree(xyz[high, :2])
    false_kinds: dict[str, int] = {}
    for i, (px, py) in enumerate(det):
        if i in used_d:
            continue
        near = high[tree.query_ball_point([px, py], 1.0)]
        kind = "nothing tall"
        if len(near):
            vals, cnt = np.unique(src[near], return_counts=True)
            kind = classes.DALES2_NAMES.get(int(vals[np.argmax(cnt)]), "?")
        false_kinds[kind] = false_kinds.get(kind, 0) + 1
    return {"true_poles": len(poles), "detected": len(det), "matched": matched,
            "precision": ratio(matched, len(det)), "recall": ratio(matched, len(poles)),
            "position_error_m": round(float(np.mean(errs)), 3) if errs else None,
            "false_detections_by_true_class": dict(sorted(false_kinds.items(), key=lambda kv: -kv[1])),
            "wire_carrying_poles": len(carriers), "matched_wire_carrying": len(used_c),
            "rejected_candidates": len(d["spans"].get("rejected_supports", []))}


def score_conductors(d: dict) -> dict:
    src, inst, xyz = d["gt_src"], d["gt_inst"], d["xyz"]
    gt_ids = np.where(src == classes.DALES2_POWERLINE, inst, 0)
    g_size, p_size, pairs = instance_overlap(gt_ids, d["conductor"].astype(np.int64))
    fits = {}
    for sp in d["spans"]["spans"]:
        for c in sp.get("conductors", []):
            fits[c["id"]] = (sp, c)
    matches = [(g, p) for g, p, _, iou in pairs if iou >= IOU_MATCH]
    gt_pts = groups(gt_ids, 1)
    rz_all, rv_all, per, sag_err = [], [], [], []
    for g, p in matches:
        if p not in fits:
            continue
        sp, c = fits[p]
        f = c["fit"]
        m = gt_pts[g]
        u, v = to_frame(sp["frame"], xyz[m, :2])
        z = xyz[m, 2]
        inside = (u >= f["u_min"] - 0.5) & (u <= f["u_max"] + 0.5)
        if inside.sum() < 5:
            continue
        S = sp["frame"]["S"]
        zf = catenary_z(f, u[inside])
        za, zb = catenary_z(f, np.array([0.0, S]))
        drop = za + (zb - za) * u[inside] / S - zf
        vf = f["v0"] + f["v1"] * u[inside] + f["tan_swing"] * drop
        rz, rv = z[inside] - zf, v[inside] - vf
        rz_all.append(rz); rv_all.append(rv)
        per.append(float(np.sqrt(np.mean(rz ** 2))))
        if not sp["partial"]:
            ref = reference_sag(u, z, S)
            if ref is not None:
                sag_err.append(c["sag_survey_m"] - ref)
    rz_all = np.concatenate(rz_all) if rz_all else np.zeros(0)
    rv_all = np.concatenate(rv_all) if rv_all else np.zeros(0)
    wire_pts = int(np.sum(gt_ids > 0))
    assigned = int(np.sum((gt_ids > 0) & (d["conductor"] >= 0)))
    # purity: share of each fitted conductor's points that are truly wire
    pred_pts = groups(d["conductor"].astype(np.int64), 0)
    impure = []
    for cid, idx in pred_pts.items():
        purity = float(np.mean(src[idx] == classes.DALES2_POWERLINE))
        if purity < 0.5 and cid in fits:
            sp, c = fits[cid]
            vals, cnt = np.unique(src[idx], return_counts=True)
            impure.append({"id": cid, "purity": round(purity, 3), "points": len(idx),
                           "mostly": classes.DALES2_NAMES.get(int(vals[np.argmax(cnt)]), "?"),
                           "partial_span": sp["partial"], "rmse_z_m": c["fit"]["rmse_z_m"],
                           "a": c["fit"]["a"], "coverage": c["fit"]["coverage"], "length_m": sp["length_m"]})
    return {
        "true_conductors": len(g_size), "fitted_conductors": len(p_size), "matched": len(matches),
        "precision": ratio(len(matches), len(p_size)), "recall": ratio(len(matches), len(g_size)),
        "true_wire_points_on_a_fitted_conductor": ratio(assigned, wire_pts),
        "fit_rmse_z_cm": round(100 * float(np.sqrt(np.mean(rz_all ** 2))), 2) if len(rz_all) else None,
        "fit_rmse_v_cm": round(100 * float(np.sqrt(np.mean(rv_all ** 2))), 2) if len(rv_all) else None,
        "fit_median_abs_z_cm": round(100 * float(np.median(np.abs(rz_all))), 2) if len(rz_all) else None,
        "fit_rmse_z_cm_per_conductor_median": round(100 * float(np.median(per)), 2) if per else None,
        "sag_error_cm_mean": round(100 * float(np.mean(sag_err)), 2) if sag_err else None,
        "sag_error_cm_mean_abs": round(100 * float(np.mean(np.abs(sag_err))), 2) if sag_err else None,
        "sag_compared": len(sag_err),
        "impure_conductors": len(impure), "impure_detail": impure,
        "_residuals": (rz_all, rv_all, np.array(sag_err)),
    }


NOT_A_TREE = 999.0  # flagged segment holds no point DALES labels tree or vegetation
VEGETATION_CLASSES = (classes.DALES2_TREE, 1)  # DALES "tree" and "vegetation" (shrubs, hedges)


def score_trees(d: dict, utility_clearance: float) -> dict:
    src, inst, xyz = d["gt_src"], d["gt_inst"], d["xyz"]
    gt_ids = np.where(src == classes.DALES2_TREE, inst, 0)
    pred = d["tree"].astype(np.int64)
    g_size, p_size, pairs = instance_overlap(gt_ids, pred)
    wire = xyz[d["gt_src"] == classes.DALES2_POWERLINE]
    if len(wire) == 0:  # every P1/P2 flag here is a false alarm
        return {"note": "no power line in tile", "flagged_p1_p2": sum(t["priority"] <= 2 for t in d["trees"])}
    wire_xy, wire_xyz = cKDTree(wire[::5, :2]), cKDTree(wire)
    gt_pts, pred_pts = groups(gt_ids, 1), groups(pred, 0)
    truth_clear, in_scope = {}, set()
    for g, n in g_size.items():
        if n < MIN_TREE_POINTS:
            continue
        idx = gt_pts[g]
        top = idx[np.argmax(xyz[idx, 2])]
        if wire_xy.query(xyz[top, :2])[0] <= TREE_SCOPE_M:
            in_scope.add(g)
            truth_clear[g] = float(wire_xyz.query(xyz[idx])[0].min())
    matched = [(g, p) for g, p, _, iou in pairs if iou >= IOU_MATCH]
    matched_scope = [m for m in matched if m[0] in in_scope]
    rec = {t["tree_id"]: t for t in d["trees"]}
    # height of matched trees: ours vs the highest true point above our ground model
    h_err = []
    hag = np.nan_to_num(d["hag"], nan=0.0)
    for g, p in matched:
        if p in rec:
            h_err.append(rec[p]["height_m"] - float(hag[gt_pts[g]].max()))
    # clearance: our survey clearance vs the distance from those of the tree's
    # points that are truly vegetation to the true wire (wire or pole points
    # our segment swallowed do not count: they would make any flag look right)
    is_tree = np.isin(src, VEGETATION_CLASSES)

    def true_clearance(tree_id):
        idx = np.asarray(pred_pts.get(tree_id, []), dtype=np.int64)
        idx = idx[is_tree[idx]] if len(idx) else idx
        return float(wire_xyz.query(xyz[idx])[0].min()) if len(idx) else None

    c_err = []
    for t in d["trees"]:
        ours = t["clearance_m"]["survey"]
        if ours is None or ours > 10:
            continue
        truth = true_clearance(t["tree_id"])
        if truth is not None:
            c_err.append(ours - truth)
    # encroachment: trees truly inside the utility clearance, and whether we flagged them P1/P2
    best_pred = {}
    for g, p, n, _ in pairs:
        if n >= 0.3 * g_size[g] and (g not in best_pred or n > best_pred[g][1]):
            best_pred[g] = (p, n)
    enc = [g for g in in_scope if truth_clear[g] < utility_clearance]
    flagged = [g for g in enc if g in best_pred and rec.get(best_pred[g][0], {}).get("priority", 9) <= 2]
    p12 = [t for t in d["trees"] if t["priority"] <= 2]
    p12_truth, p12_moved = [], []  # moved: true distance less the hot-day/blowout movement we modelled
    for t in p12:
        truth = true_clearance(t["tree_id"])
        p12_truth.append(NOT_A_TREE if truth is None else truth)
        c = t["clearance_m"]
        move = c["survey"] - c["worst"] if c["survey"] is not None and c["worst"] is not None else 0.0
        p12_moved.append(NOT_A_TREE if truth is None else truth - move)
    return {
        "true_trees_near_lines": len(in_scope), "segments": len(p_size), "matched": len(matched),
        "precision": ratio(len(matched), len(p_size)), "recall_near_lines": ratio(len(matched_scope), len(in_scope)),
        "height_error_m_mean": round(float(np.mean(h_err)), 3) if h_err else None,
        "height_error_m_mean_abs": round(float(np.mean(np.abs(h_err))), 3) if h_err else None,
        "clearance_error_m_mean": round(float(np.mean(c_err)), 3) if c_err else None,
        "clearance_error_m_mean_abs": round(float(np.mean(np.abs(c_err))), 3) if c_err else None,
        "clearance_compared": len(c_err),
        "true_encroachments": len(enc), "true_encroachments_flagged_p1_p2": len(flagged),
        "flagged_p1_p2": len(p12), "flagged_not_a_tree": sum(c == NOT_A_TREE for c in p12_truth),
        "flagged_true_clearance_m": [round(c, 2) if c is not None else None for c in p12_truth],
        "flagged_true_worst_m": [round(c, 2) for c in p12_moved],
        "_errors": (np.array(h_err), np.array(c_err)),
    }


def score_timing(d: dict) -> dict:
    t = d["timing"]
    blocks = t["blocks"]
    steady = blocks[:-1] if len(blocks) > 1 else blocks
    keys = ["device", "rate_scale", "points", "flight_s", "scanner_rate_pts_s", "processing_s", "throughput_pts_s",
            "block_period_s", "max_lag_s", "mean_lag_s", "report_latency_median_s", "report_latency_max_s", "alerts"]
    out = {k: t[k] for k in keys}
    out["max_lag_s_before_final_flush"] = round(max(b["lag_s"] for b in steady), 3)
    out["final_flush_s"] = round(blocks[-1]["wall_s"], 3)
    out["stage_mean_s"] = {k: round(float(np.mean([b[k] for b in blocks if b["points"]])), 4)
                           for k in ["ground_s", "classify_s", "downstream_s", "wall_s"]}
    return out


def evaluate_tile(streams: Path, run_dir: Path, cfg: dict) -> dict:
    d = load_tile(streams, run_dir)
    return {"tile": d["tile"], "points": score_points(d), "poles": score_poles(d), "conductors": score_conductors(d),
            "trees": score_trees(d, cfg["line.utility_clearance_m"]), "timing": score_timing(d)}


# ------------------------------------------------------------------ totals

def combine(results: list[dict]) -> dict:
    tot: dict = {"tiles": [r["tile"] for r in results], "points": {}}
    for name in classes.NAMES:
        tp = sum(r["points"][name]["tp"] for r in results)
        fp = sum(r["points"][name]["fp"] for r in results)
        fn = sum(r["points"][name]["fn"] for r in results)
        tot["points"][name] = {"precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn), "iou": ratio(tp, tp + fp + fn)}
    s = lambda sec, k: sum(r[sec][k] or 0 for r in results if k in r[sec])  # noqa: E731
    tot["poles"] = {"true": s("poles", "true_poles"), "detected": s("poles", "detected"), "matched": s("poles", "matched")}
    tot["poles"]["precision"] = ratio(tot["poles"]["matched"], tot["poles"]["detected"])
    tot["poles"]["recall"] = ratio(tot["poles"]["matched"], tot["poles"]["true"])
    kinds: dict[str, int] = {}
    for r in results:
        for k, v in r["poles"]["false_detections_by_true_class"].items():
            kinds[k] = kinds.get(k, 0) + v
    tot["poles"]["false_detections_by_true_class"] = dict(sorted(kinds.items(), key=lambda kv: -kv[1]))
    sc = {"true": s("poles", "wire_carrying_poles"), "detected": s("poles", "detected"),
          "matched": s("poles", "matched_wire_carrying")}
    sc["precision"] = ratio(sc["matched"], sc["detected"])
    sc["recall"] = ratio(sc["matched"], sc["true"])
    tot["supports_any_pole_with_wire"] = sc
    tot["poles"]["rejected_candidates"] = s("poles", "rejected_candidates")
    c = {"true": s("conductors", "true_conductors"), "fitted": s("conductors", "fitted_conductors"),
         "matched": s("conductors", "matched")}
    c["precision"], c["recall"] = ratio(c["matched"], c["fitted"]), ratio(c["matched"], c["true"])
    rz = np.concatenate([r["conductors"]["_residuals"][0] for r in results])
    rv = np.concatenate([r["conductors"]["_residuals"][1] for r in results])
    se = np.concatenate([r["conductors"]["_residuals"][2] for r in results])
    c["fit_rmse_z_cm"] = round(100 * float(np.sqrt(np.mean(rz ** 2))), 2) if len(rz) else None
    c["fit_rmse_v_cm"] = round(100 * float(np.sqrt(np.mean(rv ** 2))), 2) if len(rv) else None
    c["fit_median_abs_z_cm"] = round(100 * float(np.median(np.abs(rz))), 2) if len(rz) else None
    c["sag_error_cm_mean"] = round(100 * float(np.mean(se)), 2) if len(se) else None
    c["sag_error_cm_mean_abs"] = round(100 * float(np.mean(np.abs(se))), 2) if len(se) else None
    c["sag_error_cm_rmse"] = round(100 * float(np.sqrt(np.mean(se ** 2))), 2) if len(se) else None
    c["sag_compared"] = int(len(se))
    c["impure_conductors"] = s("conductors", "impure_conductors")
    tot["conductors"] = c
    tr = [r["trees"] for r in results if "matched" in r["trees"]]
    t = {k: sum(x[k] for x in tr) for k in ["true_trees_near_lines", "segments", "matched", "true_encroachments",
                                             "true_encroachments_flagged_p1_p2", "flagged_p1_p2", "flagged_not_a_tree"]}
    t["precision"] = ratio(t["matched"], t["segments"])
    t["recall_near_lines"] = ratio(sum(round((x["recall_near_lines"] or 0) * x["true_trees_near_lines"]) for x in tr),
                                   t["true_trees_near_lines"])
    h = np.concatenate([x["_errors"][0] for x in tr]) if tr else np.zeros(0)
    ce = np.concatenate([x["_errors"][1] for x in tr]) if tr else np.zeros(0)
    t["height_error_m_mean_abs"] = round(float(np.mean(np.abs(h))), 3) if len(h) else None
    t["clearance_error_m_mean"] = round(float(np.mean(ce)), 3) if len(ce) else None
    t["clearance_error_m_mean_abs"] = round(float(np.mean(np.abs(ce))), 3) if len(ce) else None
    t["clearance_compared"] = int(len(ce))
    t["encroachment_recall"] = ratio(t["true_encroachments_flagged_p1_p2"], t["true_encroachments"])
    flagged = [c for x in tr for c in x["flagged_true_clearance_m"] if c is not None]
    t["flagged_true_clearance_m_share_under_3"] = ratio(sum(c < 3 for c in flagged), len(flagged))
    t["flagged_true_clearance_m_share_under_6"] = ratio(sum(c < 6 for c in flagged), len(flagged))
    moved = [c for x in tr for c in x.get("flagged_true_worst_m", [])]
    t["flagged_true_worst_m_share_under_3"] = ratio(sum(c < 3 for c in moved), len(moved))
    t["flagged_p1_p2_on_tiles_without_line"] = sum(r["trees"]["flagged_p1_p2"] for r in results if "note" in r["trees"])
    tot["trees"] = t
    tm = [r["timing"] for r in results]
    tot["timing"] = {
        "points": sum(x["points"] for x in tm), "flight_s": round(sum(x["flight_s"] for x in tm), 2),
        "processing_s": round(sum(x["processing_s"] for x in tm), 2),
        "throughput_pts_s": round(sum(x["points"] for x in tm) / sum(x["processing_s"] for x in tm)),
        "worst_lag_s_before_final_flush": max(x["max_lag_s_before_final_flush"] for x in tm),
        "worst_final_flush_s": max(x["final_flush_s"] for x in tm),
        "report_latency_median_s_per_tile": [x["report_latency_median_s"] for x in tm],
        "report_latency_max_s": max(x["report_latency_max_s"] or 0 for x in tm),
    }
    return tot


def strip_private(obj):
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not k.startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--streams", type=Path, default=Path("data/streams"))
    ap.add_argument("--runs", type=Path, default=Path("out"))
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--headline-skip", nargs="*", default=[], help="tiles left out of a second total, total_headline")
    ap.add_argument("tiles", nargs="+")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    results = []
    for tile in args.tiles:
        r = evaluate_tile(args.streams, args.runs / tile, cfg)
        results.append(r)
        print(json.dumps(strip_private({k: r[k] for k in ["tile", "poles", "conductors"]}))[:600])
    report = {"total": combine(results), "tiles": results}
    if args.headline_skip:
        report["total_headline"] = combine([r for r in results if r["tile"] not in args.headline_skip])
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(strip_private(report), indent=1))
    print(json.dumps(strip_private(report["total"]), indent=1))


if __name__ == "__main__":
    main()
