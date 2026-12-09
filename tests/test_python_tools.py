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
