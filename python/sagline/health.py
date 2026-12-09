"""Tree vigour from a multispectral orthomosaic (Sentera 6X or similar).

For every tree in a run, the crown disc is cut from the image and two
indices are taken over its vegetation pixels:

  NDVI = (NIR - red) / (NIR + red)            canopy amount and greenness
  NDRE = (NIR - red edge) / (NIR + red edge)  chlorophyll; drops early under stress

Absolute index values depend on species, season, sun and calibration, so a
tree is flagged against the other trees of the same flight: a robust z-score
of its median NDRE (median and MAD over all measured trees). A dying tree that
can fall onto a conductor (positive fall margin) is the case this is for.

Sentera 6X bands: 1 blue 475 nm, 2 green 550, 3 red 670, 4 red edge 715,
5 NIR 840. Ratios cancel a common scale, so reflectance in 0-1 or 0-65535
both work, as long as every band uses the same one.

    python -m sagline.health --run out/run/TILE --image ortho.tif --bands red=3,rededge=4,nir=5
    python -m sagline.health --run out/run/TILE --band red=r.tif --band rededge=re.tif --band nir=n.tif
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

MIN_PIXELS = 20      # vegetation pixels a crown needs to be measured
MIN_TREES = 10       # trees needed before anyone is compared with the rest
VEG_NDVI = 0.2       # pixels below this are road, roof or soil showing through
LOW_VIGOUR_Z = -2.5  # robust z of NDRE below this: flagged
SPARSE_NDVI = 0.35   # median NDVI below this over a whole crown: sparse or dead


class Raster:
    """One north-up GeoTIFF band (or several), with its pixel grid."""

    def __init__(self, path: Path):
        with tifffile.TiffFile(path) as tif:
            geo = tif.geotiff_metadata or {}
            page = tif.pages[0]
            self.data = page.asarray()
            self.axes = page.axes
            self.pages = len(tif.pages)
            self.extra = [p.asarray() for p in tif.pages[1:]] if self.pages > 1 else []
        scale, tie = geo.get("ModelPixelScale"), geo.get("ModelTiepoint")
        if scale is None or tie is None:
            raise ValueError(f"{path}: no GeoTIFF pixel scale or tie point; a north-up georeferenced image is needed")
        if "ModelTransformation" in geo:
            raise ValueError(f"{path}: rotated images are not supported")
        self.sx, self.sy = float(scale[0]), float(scale[1])
        self.tx = float(tie[3]) - float(tie[0]) * self.sx
        self.ty = float(tie[4]) + float(tie[1]) * self.sy
        self.epsg = geo.get("ProjectedCSTypeGeoKey")
        self.epsg = int(self.epsg) if isinstance(self.epsg, (int, np.integer)) else None

    def band(self, k: int) -> np.ndarray:
        """Band k (1-based) as float32 rows x columns."""
        d = self.data
        if self.pages > 1:
            d = ([self.data] + self.extra)[k - 1]
        elif d.ndim == 3:
            d = d[k - 1] if self.axes.startswith("S") else d[..., k - 1]
        elif k != 1:
            raise ValueError("single-band image: only band 1 exists")
        return d.astype(np.float32)

    def window(self, e: float, n: float, r: float):
        """Row/column slices covering a disc of radius r at (e, n), and pixel centres."""
        c0, c1 = int(np.floor((e - r - self.tx) / self.sx)), int(np.ceil((e + r - self.tx) / self.sx))
        r0, r1 = int(np.floor((self.ty - (n + r)) / self.sy)), int(np.ceil((self.ty - (n - r)) / self.sy))
        h, w = self.data.shape[-2:] if (self.data.ndim == 2 or self.axes.startswith("S")) else self.data.shape[:2]
        c0, c1, r0, r1 = max(c0, 0), min(c1, w), max(r0, 0), min(r1, h)
        if c0 >= c1 or r0 >= r1:
            return None
        cols = self.tx + (np.arange(c0, c1) + 0.5) * self.sx
        rows = self.ty - (np.arange(r0, r1) + 0.5) * self.sy
        ee, nn = np.meshgrid(cols, rows)
        return (slice(r0, r1), slice(c0, c1)), np.hypot(ee - e, nn - n) <= r


def load_bands(args) -> tuple[dict[str, np.ndarray], Raster]:
    if args.image:
        ras = Raster(Path(args.image))
        idx = dict(kv.split("=") for kv in args.bands.split(","))
        return {k: ras.band(int(v)) for k, v in idx.items()}, ras
    bands, ras = {}, None
    for kv in args.band:
        name, path = kv.split("=", 1)
        r = Raster(Path(path))
        if ras is not None and (r.sx, r.sy, r.tx, r.ty, r.data.shape) != (ras.sx, ras.sy, ras.tx, ras.ty, ras.data.shape):
            raise ValueError("band files must share one pixel grid (export them from one orthomosaic)")
        bands[name], ras = r.band(1), r
    return bands, ras


def ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    s = a + b
    return np.where(s > 0, (a - b) / np.where(s > 0, s, 1), np.nan)


def measure(trees: list[dict], bands: dict[str, np.ndarray], ras: Raster, to_image=None) -> list[dict]:
    for need in ("red", "rededge", "nir"):
        if need not in bands:
            raise ValueError(f"band '{need}' is missing")
    out = []
    for t in trees:
        e, n = t["top"]["easting"], t["top"]["northing"]
        if to_image is not None:
            e, n = to_image(e, n)
        rec = {"tree_id": t["tree_id"], "pixels": 0, "ndvi_median": None, "ndre_median": None, "ndre_z": None, "flag": ""}
        win = ras.window(e, n, max(t["crown_radius_m"], 2 * max(ras.sx, ras.sy)))
        if win is not None:
            sl, disc = win
            red, re_, nir = (bands[k][sl][disc] for k in ("red", "rededge", "nir"))
            ndvi, ndre = ratio(nir, red), ratio(nir, re_)
            veg = np.isfinite(ndvi) & np.isfinite(ndre) & (ndvi >= VEG_NDVI)
            rec["pixels"] = int(veg.sum())
            if veg.sum() >= MIN_PIXELS:
                rec["ndvi_median"] = round(float(np.median(ndvi[veg])), 4)
                rec["ndre_median"] = round(float(np.median(ndre[veg])), 4)
            elif disc.sum() >= MIN_PIXELS and np.isfinite(ndvi).any():
                rec["ndvi_median"] = round(float(np.nanmedian(ndvi)), 4)  # crown is mostly not green
        out.append(rec)
    measured = [r for r in out if r["ndre_median"] is not None]
    if len(measured) >= MIN_TREES:
        v = np.array([r["ndre_median"] for r in measured])
        med, mad = float(np.median(v)), float(np.median(np.abs(v - np.median(v))))
        for r in measured:
            r["ndre_z"] = round((r["ndre_median"] - med) / (1.4826 * mad), 2) if mad > 0 else 0.0
            if r["ndre_z"] < LOW_VIGOUR_Z:
                r["flag"] = "low vigour"
    for r in out:
        if r["ndvi_median"] is not None and r["ndvi_median"] < SPARSE_NDVI:
            r["flag"] = "sparse or dead canopy"
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", required=True, help="run folder holding trees.json and spans.json")
    ap.add_argument("--image", help="multi-band orthomosaic GeoTIFF")
    ap.add_argument("--bands", default="red=3,rededge=4,nir=5", help="1-based band numbers in --image (6X default)")
    ap.add_argument("--band", action="append", default=[], help="name=path for one-band files (red, rededge, nir)")
    ap.add_argument("--image-epsg", type=int, help="image CRS when its GeoTIFF keys do not say")
    ap.add_argument("--out", help="output JSON (default: RUN/health.json)")
    args = ap.parse_args(argv)
    if bool(args.image) == bool(args.band):
        ap.error("give --image or --band (not both)")
    run = Path(args.run)
    trees = json.load(open(run / "trees.json"))
    trees = trees["trees"] if isinstance(trees, dict) else trees
    run_epsg = json.load(open(run / "spans.json")).get("epsg")
    bands, ras = load_bands(args)
    img_epsg = args.image_epsg or ras.epsg or run_epsg
    to_image = None
    if run_epsg and img_epsg and int(img_epsg) != int(run_epsg):
        from pyproj import Transformer
        tf = Transformer.from_crs(int(run_epsg), int(img_epsg), always_xy=True)
        to_image = tf.transform
    res = measure(trees, bands, ras, to_image)
    flagged = [r for r in res if r["flag"]]
    out = Path(args.out) if args.out else run / "health.json"
    out.write_text(json.dumps({
        "image_pixel_m": [ras.sx, ras.sy], "image_epsg": img_epsg, "trees_measured": sum(r["ndre_median"] is not None for r in res),
        "method": {"veg_ndvi": VEG_NDVI, "min_pixels": MIN_PIXELS, "low_vigour_z": LOW_VIGOUR_Z, "sparse_ndvi": SPARSE_NDVI},
        "trees": res}, indent=1), encoding="utf-8")
    print(f"{run.name}: {len(res)} trees, {sum(r['ndre_median'] is not None for r in res)} measured, "
          f"{len(flagged)} flagged -> {out}")


if __name__ == "__main__":
    main()
