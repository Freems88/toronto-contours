#!/usr/bin/env python3
"""Toronto 1 m contour map pipeline.

Builds contour vector tiles (PMTiles) and an optional hillshade from the
NRCan HRDEM 1 m DTM mosaic, clipped to the City of Toronto.

Every step reads the previous step's file and writes its own, so `make` (or
`python contours.py all`) rebuilds everything from scratch.

    python contours.py all --area test      # Christie Pits to the Humber
    python contours.py all --area city      # whole city
    python contours.py smoothing-crops      # before/after PNGs for picking sigma
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"

# --- Data sources -----------------------------------------------------------
HRDEM_DTM = ("/vsicurl/https://canelevation-dem.s3.ca-central-1.amazonaws.com/"
             "hrdem-mosaic-1m/8_2-mosaic-1m-dtm.tif")  # EPSG:3979, CGVD2013
TORONTO_BOUNDARY_ZIP = (
    "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/"
    "841fb820-46d0-46ac-8dcb-d20f27e57bcc/resource/"
    "41bf97f0-da1a-46a9-ac25-5ce0078d6760/download/toronto-boundary-wgs84.zip")

# --- Settings ---------------------------------------------------------------
WORK_CRS = "EPSG:2952"        # NAD83(CSRS) / MTM zone 10: Toronto's own grid
CLIP_BUFFER_M = 100           # buffer around the city boundary
WATER_MAX_M = 75.4            # below this = Lake Ontario / harbour surface (~75.0 m CGVD2013)
SIGMA_M = float(os.environ.get("SIGMA", 2.0))   # Gaussian sigma in metres (0 = none)
SIMPLIFY_M = 0.5              # Douglas-Peucker tolerance before tiling
MINZOOM, MAXZOOM = 10, 16     # 10 m from z10, 5 m from z13, 1 m from z15
Z5, Z1 = 13, 15
HILLSHADE_RES_M = 2.0
HILLSHADE_MAXZOOM = 16

AREAS = {
    # lon/lat bboxes, intersected with the city boundary
    "test": (-79.505, 43.630, -79.400, 43.680),   # Humber to Christie Pits / Annex
    "city": None,
}
CROPS = {
    # name: (lon, lat, half-size in m)
    "don-pottery-rd": (-79.3640, 43.6870, 300),
    "annex": (-79.4060, 43.6690, 250),
}

GDAL_ENV = {
    "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
    "CPL_VSIL_CURL_ALLOWED_EXTENSIONS": ".tif",
    "GDAL_HTTP_MERGE_CONSECUTIVE_RANGES": "YES",
    "GDAL_HTTP_MULTIPLEX": "YES",
    "GDAL_HTTP_VERSION": "2",
    "VSI_CACHE": "TRUE",
    "GDAL_CACHEMAX": "1024",
}
os.environ.update({k: v for k, v in GDAL_ENV.items() if k not in os.environ})


def run(cmd: list[str], **kw):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, **kw)


def adir(area: str) -> Path:
    d = BUILD / area
    d.mkdir(parents=True, exist_ok=True)
    return d


# --- 0. Boundary ------------------------------------------------------------
def boundary(args):
    import geopandas as gpd
    from shapely.geometry import box

    d = BUILD / "boundary"
    d.mkdir(parents=True, exist_ok=True)
    z = d / "toronto-boundary-wgs84.zip"
    if not z.exists():
        print("downloading Toronto boundary")
        urllib.request.urlretrieve(TORONTO_BOUNDARY_ZIP, z)
    with zipfile.ZipFile(z) as zf:
        zf.extractall(d / "shp")
    shp = next((d / "shp").rglob("*.shp"))
    city = gpd.read_file(shp).to_crs(WORK_CRS).union_all()
    gpd.GeoDataFrame(geometry=[city], crs=WORK_CRS).to_crs(4326).to_file(
        d / "toronto.geojson", driver="GeoJSON")
    for area, bb in AREAS.items():
        clip = city.buffer(CLIP_BUFFER_M)
        if bb:
            b = gpd.GeoSeries([box(*bb)], crs=4326).to_crs(WORK_CRS)[0]
            clip = clip.intersection(b)
        gpd.GeoDataFrame(geometry=[clip], crs=WORK_CRS).to_file(
            adir(area) / "clip.gpkg", driver="GPKG")
        print(area, "clip area km2:", round(clip.area / 1e6, 1))


# --- 1. Fetch + mosaic ------------------------------------------------------
def copy_blocks(clip_3979, dst_path: Path, threads=16):
    """Download the 512x512 blocks of the HRDEM COG that intersect clip_3979.

    The mosaic is a 500 km x 500 km Float32 COG; Toronto needs about 2.6 GB of it.
    Reading block by block means no byte is fetched twice and nothing outside
    the city (e.g. Lake Ontario) is fetched at all.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    import numpy as np
    import rasterio
    from rasterio.windows import Window
    from shapely.geometry import box

    local = threading.local()
    with rasterio.open(HRDEM_DTM) as src:
        gt, bs, nod = src.transform, 512, src.nodata
        x0, y0, x1, y1 = clip_3979.bounds
        c0, c1 = int((x0 - gt.c) // bs), int((x1 - gt.c) // bs)
        r0, r1 = int((gt.f - y1) // bs), int((gt.f - y0) // bs)
        prof = src.profile.copy()
    prof.update(driver="GTiff", width=(c1 - c0 + 1) * bs, height=(r1 - r0 + 1) * bs,
                transform=rasterio.Affine(1, 0, gt.c + c0 * bs, 0, -1, gt.f - r0 * bs),
                tiled=True, blockxsize=bs, blockysize=bs, compress="zstd", predictor=3,
                bigtiff="yes")
    prof.pop("overviews", None)
    jobs = [(r, c) for r in range(r0, r1 + 1) for c in range(c0, c1 + 1)
            if box(gt.c + c * bs, gt.f - (r + 1) * bs,
                   gt.c + (c + 1) * bs, gt.f - r * bs).intersects(clip_3979)]
    print(f"fetching {len(jobs)} blocks of {bs}x{bs}", flush=True)

    def get(rc):
        if not hasattr(local, "ds"):
            local.ds = rasterio.open(HRDEM_DTM)
        r, c = rc
        return rc, local.ds.read(1, window=Window(c * bs, r * bs, bs, bs))

    lock = threading.Lock()
    with rasterio.open(dst_path, "w", **prof) as dst:
        with ThreadPoolExecutor(threads) as ex:
            for i, ((r, c), a) in enumerate(ex.map(get, jobs)):
                with lock:
                    dst.write(a, 1, window=Window((c - c0) * bs, (r - r0) * bs, bs, bs))
                if i % 200 == 0:
                    print(f"  {i}/{len(jobs)}", flush=True)


def fetch(args):
    """Read only the needed part of the remote COG, warp to EPSG:2952 at 1 m."""
    import geopandas as gpd

    d = adir(args.area)
    clip = d / "clip.gpkg"
    if not clip.exists():
        boundary(args)
    xmin, ymin, xmax, ymax = gpd.read_file(clip).total_bounds
    xmin, ymin = math.floor(xmin), math.floor(ymin)
    xmax, ymax = math.ceil(xmax), math.ceil(ymax)
    out = d / "dtm.tif"
    # Step 1: copy only the remote COG blocks that touch the clip polygon.
    src = d / "dtm_3979.tif"
    copy_blocks(gpd.read_file(clip).to_crs("EPSG:3979").union_all(), src)
    # Step 2: warp locally to EPSG:2952 and clip to the buffered boundary.
    run(["gdalwarp", "-overwrite", "-t_srs", WORK_CRS, "-tr", 1, 1, "-tap",
         "-te", xmin, ymin, xmax, ymax, "-r", "bilinear",
         "-cutline", clip, "-dstnodata", -32767, "-wo", "NUM_THREADS=ALL_CPUS",
         "-multi", "-wm", "2048", "-of", "COG",
         "-co", "COMPRESS=ZSTD", "-co", "PREDICTOR=FLOATING_POINT",
         "-co", "BLOCKSIZE=512", "-co", "BIGTIFF=YES", "-co", "NUM_THREADS=ALL_CPUS",
         src, out])
    src.unlink()


# --- 2. Smooth --------------------------------------------------------------
def smooth_array(a, nodata, sigma):
    """NaN-aware Gaussian blur; water and nodata stay masked."""
    import numpy as np
    from scipy.ndimage import gaussian_filter

    valid = (a != nodata) & (a >= WATER_MAX_M)
    if sigma <= 0:
        return np.where(valid, a, nodata).astype("float32")
    v = np.where(valid, a, 0).astype("float32")
    w = valid.astype("float32")
    num = gaussian_filter(v, sigma, mode="nearest", truncate=3.0)
    den = gaussian_filter(w, sigma, mode="nearest", truncate=3.0)
    out = np.where(valid & (den > 1e-3), num / np.maximum(den, 1e-3), nodata)
    return out.astype("float32")


def smooth_file(src_path: Path, dst_path: Path, sigma_m: float, block=2048):
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(src_path) as src:
        sigma = sigma_m / src.res[0]
        pad = int(math.ceil(3 * sigma)) + 1
        prof = src.profile.copy()
        prof.update(driver="GTiff", tiled=True, blockxsize=512, blockysize=512,
                    compress="zstd", predictor=3, bigtiff="yes", dtype="float32")
        tmp = dst_path.with_suffix(".tmp.tif")
        with rasterio.open(tmp, "w", **prof) as dst:
            for row in range(0, src.height, block):
                for col in range(0, src.width, block):
                    h = min(block, src.height - row)
                    wd = min(block, src.width - col)
                    win = Window(col - pad, row - pad, wd + 2 * pad, h + 2 * pad)
                    a = src.read(1, window=win, boundless=True, fill_value=src.nodata)
                    s = smooth_array(a, src.nodata, sigma)[pad:pad + h, pad:pad + wd]
                    dst.write(s, 1, window=Window(col, row, wd, h))
    run(["gdal_translate", "-q", "-of", "COG", "-co", "COMPRESS=ZSTD",
         "-co", "PREDICTOR=FLOATING_POINT", "-co", "BIGTIFF=YES",
         "-co", "NUM_THREADS=ALL_CPUS", tmp, dst_path])
    tmp.unlink()


def smooth(args):
    d = adir(args.area)
    smooth_file(d / "dtm.tif", d / "dtm_smooth.tif", SIGMA_M)


# --- 3. Contours ------------------------------------------------------------
def contour_file(dem: Path, out_fgb: Path, simplify=SIMPLIFY_M, t_srs="EPSG:4326"):
    raw = out_fgb.with_name(out_fgb.stem + "_raw.fgb")
    for p in (raw, out_fgb):
        if p.exists():
            p.unlink()
    run(["gdal_contour", "-q", "-i", 1, "-a", "elev", "-f", "FlatGeobuf", "-nln", "raw", dem, raw])
    layer = "raw"
    sql = (f"SELECT CAST(ROUND(elev) AS INTEGER) AS elev, "
           f"CAST(CAST(ROUND(elev) AS INTEGER) % 5 = 0 AS INTEGER) AS is_5m, "
           f"CAST(CAST(ROUND(elev) AS INTEGER) % 10 = 0 AS INTEGER) AS is_10m, "
           f"ST_SimplifyPreserveTopology(geometry, {simplify}) AS geometry "
           f"FROM \"{layer}\" WHERE ST_Length(geometry) >= 4")
    cmd = ["ogr2ogr", "-f", "FlatGeobuf", "-dialect", "SQLite", "-sql", sql,
           "-nln", "contours", "-nlt", "LINESTRING"]
    if t_srs:
        cmd += ["-t_srs", t_srs]
    run(cmd + [out_fgb, raw])
    raw.unlink()


def contour(args):
    d = adir(args.area)
    contour_file(d / "dtm_smooth.tif", d / "contours.fgb")


# --- 4/5. Vector tiles ------------------------------------------------------
def tiles(args):
    d = adir(args.area)
    out = d / "contours.pmtiles"
    flt = {"contours": ["any",
                        ["==", "is_10m", 1],
                        ["all", [">=", "$zoom", Z5], ["==", "is_5m", 1]],
                        [">=", "$zoom", Z1]]}
    run(["tippecanoe", "-f", "-o", out, "-l", "contours",
         "-Z", MINZOOM, "-z", MAXZOOM, "-j", json.dumps(flt),
         "-T", "elev:int", "-T", "is_5m:int", "-T", "is_10m:int",
         "--no-feature-limit", "--no-tile-size-limit",
         "--simplification=2", "--buffer=8", "-P",
         "-n", "Toronto 1 m contours", "-N", "1 m contours from NRCan HRDEM 1 m DTM (OGL-Canada)",
         d / "contours.fgb"])
    report(args)


def dir_size(path: Path) -> tuple[int, int]:
    n = size = 0
    for p in path.rglob("*"):
        if p.is_file():
            n += 1
            size += p.stat().st_size
    return n, size


def report(args):
    d = adir(args.area)
    out = d / "contours.pmtiles"
    zxy = d / "zxy"
    if zxy.exists():
        shutil.rmtree(zxy)
    # GitHub Pages can't send Content-Encoding: gzip for .pbf, so export uncompressed.
    run(["tile-join", "-f", "-q", "--no-tile-compression", "--no-tile-size-limit",
         "-e", zxy, out])
    n, s = dir_size(zxy)
    big = max((p.stat().st_size for p in zxy.rglob("*.pbf")), default=0)
    info = {
        "area": args.area, "sigma_m": SIGMA_M,
        "contours_fgb_mb": round((d / "contours.fgb").stat().st_size / 1e6, 1),
        "pmtiles_mb": round(out.stat().st_size / 1e6, 1),
        "zxy_files": n, "zxy_mb": round(s / 1e6, 1),
        "zxy_largest_tile_kb": round(big / 1e3, 1),
    }
    for f in ("hillshade.pmtiles",):
        if (d / f).exists():
            info[f.replace(".", "_") + "_mb"] = round((d / f).stat().st_size / 1e6, 1)
    (d / "report.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))
    shutil.rmtree(zxy) if not args.keep_zxy else None


# --- 6. Hillshade -----------------------------------------------------------
def hillshade(args):
    d = adir(args.area)
    dem2 = d / "dtm_2m.tif"
    hs = d / "hillshade_2952.tif"
    run(["gdalwarp", "-q", "-overwrite", "-tr", HILLSHADE_RES_M, HILLSHADE_RES_M,
         "-r", "average", "-co", "COMPRESS=ZSTD", "-co", "BIGTIFF=YES", "-co", "TILED=YES",
         d / "dtm.tif", dem2])
    run(["gdaldem", "hillshade", "-q", "-multidirectional", "-z", 2,
         "-co", "COMPRESS=ZSTD", "-co", "BIGTIFF=YES", "-co", "TILED=YES", dem2, hs])
    # Alpha so the lake and outside-city are transparent; then web mercator tiles
    merc = d / "hillshade_3857.tif"
    run(["gdalwarp", "-q", "-overwrite", "-t_srs", "EPSG:3857", "-r", "bilinear",
         "-dstalpha", "-srcnodata", 0, "-co", "COMPRESS=ZSTD", "-co", "BIGTIFF=YES",
         "-co", "TILED=YES", hs, merc])
    mb = d / "hillshade.mbtiles"
    if mb.exists():
        mb.unlink()
    run(["gdal_translate", "-q", "-of", "MBTILES", "-co", "TILE_FORMAT=WEBP",
         "-co", "QUALITY=75", "-co", f"ZOOM_LEVEL_STRATEGY=UPPER",
         "-co", "RESAMPLING=BILINEAR", merc, mb])
    run(["gdaladdo", "-q", "-r", "average", mb, 2, 4, 8, 16, 32, 64])
    out = d / "hillshade.pmtiles"
    run(["pmtiles", "convert", mb, out])
    for p in (dem2, hs, merc, mb):
        p.unlink()
    print("hillshade.pmtiles MB:", round(out.stat().st_size / 1e6, 1))


# --- Smoothing comparison crops -------------------------------------------
def smoothing_crops(args):
    import geopandas as gpd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import rasterio
    from shapely.geometry import Point

    d = adir("crops")
    sigmas = [float(s) for s in args.sigmas.split(",")]
    for name, (lon, lat, half) in CROPS.items():
        p = gpd.GeoSeries([Point(lon, lat)], crs=4326).to_crs(WORK_CRS)[0]
        te = [round(p.x - half), round(p.y - half), round(p.x + half), round(p.y + half)]
        dem = d / f"{name}.tif"
        if not dem.exists():
            run(["gdalwarp", "-q", "-t_srs", WORK_CRS, "-tr", 1, 1, "-te", *te,
                 "-r", "bilinear", "-dstnodata", -32767, HRDEM_DTM, dem])
        with rasterio.open(dem) as r:
            a, nod = r.read(1), r.nodata
        hs = None
        fig, axes = plt.subplots(1, len(sigmas), figsize=(5 * len(sigmas), 5.4), dpi=110)
        for ax, s in zip(axes, sigmas):
            z = smooth_array(a, nod, s)
            z = np.where(z == nod, np.nan, z)
            if hs is None:
                gy, gx = np.gradient(np.where(np.isnan(z), np.nanmean(z), z))
                hs = np.clip(0.6 + (-gx + gy) * 0.35, 0, 1)
            ax.imshow(hs, cmap="gray", vmin=-0.8, vmax=1.2, extent=[0, 2 * half, 0, 2 * half])
            lv = np.arange(np.floor(np.nanmin(z)), np.ceil(np.nanmax(z)) + 1, 1)
            zz = np.flipud(z)
            for step, lw, col in ((1, 0.7, "#c2410c"), (5, 1.3, "#7c2d12"), (10, 2.0, "#431407")):
                ax.contour(zz, levels=lv[lv % step == 0], colors=col, linewidths=lw,
                           extent=[0, 2 * half, 0, 2 * half])
            ax.set_title("raw (no smoothing)" if s == 0 else f"Gaussian sigma {s:g} m", fontsize=13)
            ax.set_xticks([]), ax.set_yticks([])
        fig.suptitle(f"{name}: 1 m contours, {2 * half} m square", fontsize=14)
        fig.tight_layout()
        out = d / f"smoothing-{name}.png"
        fig.savefig(out)
        plt.close(fig)
        print("wrote", out)


def all_steps(args):
    boundary(args)
    fetch(args)
    smooth(args)
    contour(args)
    if args.hillshade:
        hillshade(args)
    tiles(args)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["boundary", "fetch", "smooth", "contour", "tiles",
                                     "hillshade", "report", "smoothing-crops", "all"])
    ap.add_argument("--area", default="test", choices=list(AREAS))
    ap.add_argument("--hillshade", action="store_true", help="also build hillshade in `all`")
    ap.add_argument("--keep-zxy", action="store_true", help="keep the z/x/y directory export")
    ap.add_argument("--sigmas", default="0,1,2,3", help="for smoothing-crops")
    args = ap.parse_args()
    fn = {"boundary": boundary, "fetch": fetch, "smooth": smooth, "contour": contour,
          "tiles": tiles, "hillshade": hillshade, "report": report,
          "smoothing-crops": smoothing_crops, "all": all_steps}[args.step]
    fn(args)


if __name__ == "__main__":
    sys.exit(main())
