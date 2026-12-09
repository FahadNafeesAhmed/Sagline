"""Train the onboard voxel classifier on DALES 2 training tiles.

    python -m sagline.train build-set --config configs/dales2.cfg data/dales2/train/*.laz
    python -m sagline.train fit --config configs/dales2.cfg

build-set, per tile: scanner feed -> GPU features (the C++ core) -> each
voxel takes the majority answer-key class of its points -> keep a random
sample capped per class. The big temporary files are deleted as soon as a
tile is done, so the whole set fits in a few hundred MB.

fit: a small network (31 -> 64 -> 64 -> 6) in PyTorch. Validation uses whole
training tiles held out from fitting; the DALES 2 test tiles are never
touched here (they are kept for the final scoreboard). Because the sample is
class balanced, the output biases are shifted back toward the real class mix
before export, by an amount picked on validation. The result is the SMLP
file the C++ core loads.
"""

from __future__ import annotations

import argparse
import json
import struct
import time
from pathlib import Path

import numpy as np

from . import classes
from .config import load_config
from .onboard import FEATURE_NAMES, NUM_FEATURES, read_features, run_features
from .prepare import prepare_dales2_tile

C = classes.NUM_CLASSES


# ----------------------------------------------------------------- build-set

def voxel_labels(voxel: np.ndarray, gt: np.ndarray, n_voxels: int):
    """Majority answer-key class of each voxel, and the share of its points that agree."""
    m = (voxel >= 0) & (gt < C)
    counts = np.bincount(voxel[m].astype(np.int64) * C + gt[m], minlength=n_voxels * C).reshape(n_voxels, C)
    total = counts.sum(axis=1)
    label = counts.argmax(axis=1).astype(np.uint8)
    label[total == 0] = classes.UNLABELED
    purity = counts.max(axis=1) / np.maximum(total, 1)
    return label, purity


def ground_filter_stats(voxel: np.ndarray, gt: np.ndarray) -> dict:
    """Per true class: how many points the ground filter took as ground."""
    out = {}
    for c in range(C):
        sel = gt == c
        n = int(sel.sum())
        out[classes.NAMES[c]] = {"points": n, "taken_as_ground": int((voxel[sel] < 0).sum())}
    return out


def build_tile(laz: Path, cfg_path: Path, cfg: dict, work: Path, out_dir: Path, cap: int, seed: int) -> dict:
    tile = laz.stem
    t0 = time.time()
    meta = prepare_dales2_tile(laz, work, cfg)
    t_prep = time.time() - t0
    sls, feat, gtf = work / f"{tile}.sls", work / f"{tile}.feat", work / f"{tile}.gt.npz"
    try:
        timing = run_features(sls, cfg_path, feat)
        ff = read_features(feat)
        gt = np.load(gtf)["sagline_class"]
        label, purity = voxel_labels(ff.voxel, gt, len(ff.features))
        population = np.bincount(label[label < C], minlength=C)
        rng = np.random.default_rng([seed, int(tile.replace("_", ""))])
        keep = []
        for c in range(C):
            idx = np.flatnonzero(label == c)
            if len(idx) > cap:
                idx = rng.choice(idx, cap, replace=False)
            keep.append(idx)
        keep = np.sort(np.concatenate(keep))
        np.savez_compressed(out_dir / f"{tile}.npz", X=ff.features[keep], y=label[keep],
                            purity=purity[keep].astype(np.float32), population=population)
        stats = {"tile": tile, "points": meta["points"], "voxels": int(len(label)),
                 "population": population.tolist(), "sampled": np.bincount(label[keep], minlength=C).tolist(),
                 "ground_filter": ground_filter_stats(ff.voxel, gt), "core_timing": timing,
                 "prepare_s": round(t_prep, 1), "total_s": round(time.time() - t0, 1)}
        (out_dir / f"{tile}.json").write_text(json.dumps(stats, indent=1))
        return stats
    finally:
        for p in (sls, feat, gtf, work / f"{tile}.json"):
            p.unlink(missing_ok=True)


def cmd_build_set(args) -> None:
    cfg = load_config(args.config)
    out_dir, work = Path(args.out), Path(args.work)
    out_dir.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    for laz in args.tiles:
        if (out_dir / f"{laz.stem}.npz").exists():
            print(f"{laz.stem}: done already, skipped", flush=True)
            continue
        s = build_tile(laz, Path(args.config), cfg, work, out_dir, args.cap, args.seed)
        g = s["ground_filter"]
        lost = {k: v["taken_as_ground"] for k, v in g.items() if k != "ground" and v["taken_as_ground"]}
        print(f"{s['tile']}: {s['points']:,} pts, {s['voxels']:,} voxels, "
              f"wire voxels {s['population'][classes.WIRE]:,}, core {s['core_timing']['classify_best_s']:.2f} s "
              f"+ ground {s['core_timing']['ground_filter_s']:.2f} s, tile {s['total_s']} s; "
              f"non-ground points taken as ground: {lost}", flush=True)


# ----------------------------------------------------------------------- fit

def load_set(set_dir: Path):
    rows = []
    for f in sorted(set_dir.glob("*.npz")):
        d = np.load(f)
        sampled = np.bincount(d["y"], minlength=C)
        w = d["population"] / np.maximum(sampled, 1)        # each sampled voxel stands for this many
        rows.append({"tile": f.stem, "X": d["X"], "y": d["y"], "purity": d["purity"],
                     "imp": w[d["y"]].astype(np.float64), "population": d["population"], "sampled": sampled})
    if not rows:
        raise SystemExit(f"no training tiles in {set_dir}; run build-set first")
    return rows


def weighted_confusion(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> np.ndarray:
    return np.bincount(y.astype(np.int64) * C + p, weights=w, minlength=C * C).reshape(C, C)


def f1_scores(conf: np.ndarray) -> np.ndarray:
    tp = np.diag(conf)
    return 2 * tp / np.maximum(conf.sum(0) + conf.sum(1), 1e-9)


def export_smlp(path: Path, layers, mean: np.ndarray, scale: np.ndarray) -> None:
    """layers: list of (W[out, in], b[out]) float32 arrays."""
    dims = [layers[0][0].shape[1]] + [W.shape[0] for W, _ in layers]
    with path.open("wb") as f:
        f.write(b"SMLP")
        f.write(struct.pack("<III", 1, dims[0], len(layers)))
        f.write(struct.pack(f"<{len(dims)}I", *dims))
        f.write(mean.astype("<f4").tobytes())
        f.write(scale.astype("<f4").tobytes())
        for W, b in layers:
            f.write(np.ascontiguousarray(W, dtype="<f4").tobytes())
            f.write(np.ascontiguousarray(b, dtype="<f4").tobytes())


def cmd_fit(args) -> None:
    import torch
    from torch import nn

    cfg = load_config(args.config)
    torch.manual_seed(args.seed)
    rows = load_set(Path(args.set))
    val_tiles = set(args.val.split(",")) if args.val else {r["tile"] for r in rows[3::7]}
    tr = [r for r in rows if r["tile"] not in val_tiles]
    va = [r for r in rows if r["tile"] in val_tiles]
    cat = lambda rs, k: np.concatenate([r[k] for r in rs])
    Xtr, ytr, ptr = cat(tr, "X"), cat(tr, "y").astype(np.int64), cat(tr, "purity")
    Xva, yva, wva = cat(va, "X"), cat(va, "y").astype(np.int64), cat(va, "imp")
    mean = Xtr.mean(0)
    scale = 1.0 / np.maximum(Xtr.std(0), 1e-6)
    print(f"train {len(tr)} tiles {len(ytr):,} voxels | validation {sorted(val_tiles)} {len(yva):,} voxels")
    print("train sample per class:", dict(zip(classes.NAMES, np.bincount(ytr, minlength=C).tolist())))

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    hidden = [int(h) for h in args.hidden.split(",")]
    dims = [NUM_FEATURES] + hidden + [C]
    mods = []
    for i in range(len(dims) - 1):
        mods.append(nn.Linear(dims[i], dims[i + 1]))
        if i + 2 < len(dims):
            mods.append(nn.ReLU())
    net = nn.Sequential(*mods).to(dev)
    xt = torch.tensor((Xtr - mean) * scale, dtype=torch.float32, device=dev)
    yt = torch.tensor(ytr, device=dev)
    pt = torch.tensor(ptr, dtype=torch.float32, device=dev)
    xv = torch.tensor((Xva - mean) * scale, dtype=torch.float32, device=dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-4)
    steps = args.epochs * ((len(yt) + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps)
    ce = nn.CrossEntropyLoss(reduction="none")

    def val_logits():
        net.eval()
        with torch.no_grad():
            out = torch.cat([net(xv[i:i + 65536]) for i in range(0, len(xv), 65536)]).cpu().numpy()
        net.train()
        return out

    best = (-1.0, None, -1)
    for ep in range(args.epochs):
        perm = torch.randperm(len(yt), device=dev)
        total = 0.0
        for i in range(0, len(perm), args.batch):
            b = perm[i:i + args.batch]
            loss = (ce(net(xt[b]), yt[b]) * pt[b]).mean()   # mixed voxels count less
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            total += float(loss.detach()) * len(b)
        f1 = f1_scores(weighted_confusion(yva, val_logits().argmax(1), wva))
        print(f"epoch {ep + 1:2d} loss {total / len(yt):.4f} | val F1 macro {f1.mean():.3f} wire {f1[classes.WIRE]:.3f} "
              f"support {f1[classes.SUPPORT]:.3f} veg {f1[classes.VEGETATION]:.3f}", flush=True)
        if f1.mean() > best[0]:
            best = (f1.mean(), {k: v.detach().clone() for k, v in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])

    # shift biases from the balanced sample toward the real class mix
    pop = np.sum([r["population"] for r in tr], axis=0).astype(np.float64)
    smp = np.bincount(ytr, minlength=C).astype(np.float64)
    shift = np.log(np.maximum(pop / pop.sum(), 1e-9)) - np.log(np.maximum(smp / smp.sum(), 1e-9))
    logits = val_logits()
    trials = []
    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        conf = weighted_confusion(yva, (logits + alpha * shift).argmax(1), wva)
        trials.append((f1_scores(conf).mean(), -alpha, alpha, conf))
    _, _, alpha, conf = max(trials, key=lambda t: (t[0], t[1]))
    f1 = f1_scores(conf)
    recall = np.diag(conf) / np.maximum(conf.sum(1), 1e-9)
    precision = np.diag(conf) / np.maximum(conf.sum(0), 1e-9)

    layers = [(m.weight.detach().cpu().numpy(), m.bias.detach().cpu().numpy()) for m in net if isinstance(m, nn.Linear)]
    layers[-1] = (layers[-1][0], layers[-1][1] + (alpha * shift).astype(np.float32))
    out = Path(args.out or cfg["model.path"])
    out.parent.mkdir(parents=True, exist_ok=True)
    export_smlp(out, layers, mean, scale)
    report = {
        "model": str(out), "dims": dims, "features": FEATURE_NAMES, "best_epoch": best[2], "epochs": args.epochs,
        "train_tiles": [r["tile"] for r in tr], "val_tiles": sorted(val_tiles),
        "train_voxels": int(len(ytr)), "val_voxels_sampled": int(len(yva)),
        "prior_shift_alpha": alpha, "prior_shift": shift.round(4).tolist(),
        "val_note": "voxel level, each sampled voxel weighted to stand for its class population in its tile",
        "val_f1": dict(zip(classes.NAMES, f1.round(4).tolist())), "val_macro_f1": round(float(f1.mean()), 4),
        "val_recall": dict(zip(classes.NAMES, recall.round(4).tolist())),
        "val_precision": dict(zip(classes.NAMES, precision.round(4).tolist())),
        "val_confusion_rows_true": conf.round(1).tolist(),
        "trials": [{"alpha": a, "macro_f1": round(float(m), 4)} for m, _, a, _ in trials],
    }
    out.with_suffix(".json").write_text(json.dumps(report, indent=1))
    print(f"best epoch {best[2]}, prior shift alpha {alpha}; validation F1:",
          {k: round(v, 3) for k, v in report["val_f1"].items()})
    print(f"wrote {out} and {out.with_suffix('.json')}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build-set", help="make the training sample from DALES 2 training tiles")
    b.add_argument("--config", required=True)
    b.add_argument("--out", default="data/trainset")
    b.add_argument("--work", default="data/work")
    b.add_argument("--cap", type=int, default=40000, help="most voxels kept per class per tile")
    b.add_argument("--seed", type=int, default=7)
    b.add_argument("tiles", nargs="+", type=Path)
    f = sub.add_parser("fit", help="train the network and export it for the C++ core")
    f.add_argument("--config", required=True)
    f.add_argument("--set", default="data/trainset")
    f.add_argument("--out", default=None, help="default: model.path from the config")
    f.add_argument("--val", default="", help="comma-separated validation tiles (default: every 7th from the 4th)")
    f.add_argument("--hidden", default="128,128")
    f.add_argument("--epochs", type=int, default=35)
    f.add_argument("--batch", type=int, default=4096)
    f.add_argument("--lr", type=float, default=3e-3)
    f.add_argument("--seed", type=int, default=7)
    args = ap.parse_args(argv)
    {"build-set": cmd_build_set, "fit": cmd_fit}[args.cmd](args)


if __name__ == "__main__":
    main()
