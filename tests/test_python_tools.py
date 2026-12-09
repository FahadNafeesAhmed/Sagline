"""Checks for the Python side: stream format, config, voxel labels, model export."""

import struct

import numpy as np

from sagline import classes
from sagline.config import load_config
from sagline.onboard import FEATURE_NAMES, to_linux_path
from sagline.stream import RECORD, StreamHeader, read_stream, write_stream
from sagline.train import export_smlp, f1_scores, voxel_labels, weighted_confusion


def test_stream_round_trip(tmp_path):
    rec = np.zeros(5, dtype=RECORD)
    rec["x"] = np.arange(5)
    rec["t"] = np.linspace(0, 1, 5)
    rec["intensity"] = 7
    h = StreamHeader(n_points=5, origin=(513500.0, 5443500.0, 0.0), epsg=26910, flags=2,
                     route_dir=(1.0, 0.0), route_origin=(0.0, 0.0), speed_mps=27.78, duration_s=1.0,
                     tile_id="5135_54435")
    write_stream(tmp_path / "a.sls", h, rec)
    h2, r2 = read_stream(tmp_path / "a.sls")
    assert h2.n_points == 5 and h2.tile_id == "5135_54435" and h2.epsg == 26910
    assert np.array_equal(r2, rec)
    assert RECORD.itemsize == 20


def test_config_types(tmp_path):
    p = tmp_path / "c.cfg"
    p.write_text("a = 1\nb = 2.5  # note\nc = true\nd = Raven,Penguin\n")
    cfg = load_config(p)
    assert cfg == {"a": 1, "b": 2.5, "c": True, "d": "Raven,Penguin"}


def test_voxel_labels_majority_and_purity():
    voxel = np.array([0, 0, 0, 1, 1, -1, 2], dtype=np.int32)
    gt = np.array([2, 2, 1, 4, 4, 0, 255], dtype=np.uint8)
    label, purity = voxel_labels(voxel, gt, 3)
    assert label.tolist() == [classes.WIRE, classes.BUILDING, classes.UNLABELED]
    assert np.allclose(purity[:2], [2 / 3, 1.0])


def test_weighted_f1():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 1, 1, 1])
    conf = weighted_confusion(y, p, np.array([1.0, 1.0, 1.0, 1.0]))
    f1 = f1_scores(conf)
    assert np.isclose(f1[0], 2 * 1 / (2 * 1 + 0 + 1))
    assert np.isclose(f1[1], 2 * 2 / (2 * 2 + 1 + 0))


def test_smlp_layout(tmp_path):
    rng = np.random.default_rng(0)
    layers = [(rng.normal(size=(4, 31)).astype(np.float32), np.zeros(4, np.float32)),
              (rng.normal(size=(6, 4)).astype(np.float32), np.ones(6, np.float32))]
    path = tmp_path / "m.smlp"
    export_smlp(path, layers, np.zeros(31), np.ones(31))
    raw = path.read_bytes()
    magic, version, nf, nl = struct.unpack("<4sIII", raw[:16])
    assert (magic, version, nf, nl) == (b"SMLP", 1, 31, 2)
    assert struct.unpack("<3I", raw[16:28]) == (31, 4, 6)
    assert len(raw) == 28 + 2 * 31 * 4 + (4 * 31 + 4 + 6 * 4 + 6) * 4
    first_w = np.frombuffer(raw[28 + 248:28 + 248 + 4 * 31 * 4], dtype="<f4").reshape(4, 31)
    assert np.array_equal(first_w, layers[0][0])


def test_feature_names_and_paths():
    assert len(FEATURE_NAMES) == 31 and FEATURE_NAMES[4] == "A_lin" and FEATURE_NAMES[-1] == "dz_C"
    assert to_linux_path("C:/x/y.sls").endswith("/x/y.sls")


def _write_geotiff(path, bands, x0, y0, px, epsg):
    import tifffile
    keys = [1, 1, 0, 3, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg]
    tifffile.imwrite(path, bands, photometric="minisblack", planarconfig="separate", extratags=[
        (33550, "d", 3, (px, px, 0.0), True),
        (33922, "d", 6, (0.0, 0.0, 0.0, x0, y0, 0.0), True),
        (34735, "H", len(keys), keys, True)])


def test_health_flags_stressed_and_dead_crowns(tmp_path):
    import json
    from sagline import health
    px, x0, y0, size = 0.1, 500000.0, 5440040.0, 400  # 40 m square, north-up
    rng = np.random.default_rng(5)
    img = np.empty((5, size, size), np.float32)
    img[2], img[3], img[4] = 0.25, 0.27, 0.30  # bare soil: red, red edge, NIR
    trees, kinds = [], ["healthy"] * 12 + ["stressed", "dead"]
    cols, rows = np.meshgrid(x0 + (np.arange(size) + 0.5) * px, y0 - (np.arange(size) + 0.5) * px)
    for i, kind in enumerate(kinds):
        e, n = x0 + 4 + 8 * (i % 4) + 2, y0 - 4 - 8 * (i // 4) - 2
        disc = np.hypot(cols - e, rows - n) <= 2.0
        g = 1 + 0.03 * rng.standard_normal()
        red, re_, nir = {"healthy": (0.05, 0.25 * g, 0.5), "stressed": (0.06, 0.36, 0.5), "dead": (0.15, 0.2, 0.2)}[kind]
        img[2][disc], img[3][disc], img[4][disc] = red, re_, nir
        trees.append({"tree_id": i, "top": {"easting": e, "northing": n}, "crown_radius_m": 2.0})
    tif = tmp_path / "ortho.tif"
    _write_geotiff(tif, img, x0, y0, px, 26910)
    run = tmp_path / "run"
    run.mkdir()
    (run / "trees.json").write_text(json.dumps({"trees": trees}))
    (run / "spans.json").write_text(json.dumps({"epsg": 26910}))
    health.main(["--run", str(run), "--image", str(tif)])
    res = {r["tree_id"]: r for r in json.loads((run / "health.json").read_text())["trees"]}
    assert all(res[i]["flag"] == "" and res[i]["pixels"] > 1000 for i in range(12))
    assert abs(res[0]["ndvi_median"] - 0.818) < 0.01
    assert res[12]["flag"] == "low vigour" and res[12]["ndre_z"] < -2.5
    assert res[13]["flag"] == "sparse or dead canopy" and res[13]["ndre_median"] is None
