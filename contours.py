#!/usr/bin/env python3
"""Toronto and Mississauga 1 m contour map pipeline.

Builds contour vector tiles (PMTiles) and an optional hillshade from the
NRCan HRDEM 1 m DTM mosaic, clipped to the cities of Toronto and Mississauga.

Every step reads the previous step's file and writes its own, so `make` (or
`python contours.py all`) rebuilds everything from scratch.

    python contours.py all --area test      # Christie Pits to the Humber
    python contours.py all --area border    # both sides of the city line, and a survey seam
    python contours.py all --area city      # everything: Toronto and Mississauga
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
CYCLING_NETWORK_GPKG = (
    "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/"
    "abbe5ee3-e249-4f86-a219-f0022eaddcc9/resource/"
    "8cacb2f1-f58e-473d-b5ae-bb0573029b64/download/cycling-network-2952.gpkg")
# U of T Map & Data Library, "Lost Rivers -- Disappearing Rivers of Toronto"
# (Borealis doi:10.5683/SP2/2AHETH, CC BY-NC-SA 4.0). LR_Toronto_Composite.gdb.tar
LOST_RIVERS_GDB_TAR = "https://borealisdata.ca/api/access/datafile/286109"
LOST_RIVERS_LAYER = "BI_Lost_Rivers_20170705"        # latest "best interpreted" network
SHORELINE_LAYER = "MDL_1882_Shoreline_wDon_WAMS"     # 1882 / 1891 lake shore
# Address points and street intersections, for the place search (OGL-Toronto).
ADDRESS_POINTS_CSV = (
    "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/"
    "abedd8bc-e3dd-4d45-8e69-79165a76e4fa/resource/"
    "64d4e54b-738f-4cd9-a9e7-8050fac8a52f/download/address-points-4326.csv")
INTERSECTIONS_CSV = (
    "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/"
    "2c83f641-7808-49ba-b80f-7011851d4e27/resource/"
    "eb42b978-02ad-4528-a033-8bebb9360c57/download/centreline-intersection-4326.csv")
# The same for Mississauga, from the City's open data (its Terms of Use are linked on the map).
MISSISSAUGA_LAYERS = "https://services6.arcgis.com/hM5ymMLbxIyWTjn2/ArcGIS/rest/services"
MISSISSAUGA_CYCLING = (MISSISSAUGA_LAYERS + "/CyclingNetwork/FeatureServer/0/query"
                       "?where=1%3D1&outFields=Location,Status,Exist_Type,Jurisdictn&outSR=4326&f=geojson")
TORONTO_BOUNDARY_ZIP = (
    "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/"
    "841fb820-46d0-46ac-8dcb-d20f27e57bcc/resource/"
    "41bf97f0-da1a-46a9-ac25-5ce0078d6760/download/toronto-boundary-wgs84.zip")
# Mississauga's limit (CSD 3521005), 2021 Census digital boundary file. It runs a
# little way into the lake, where everything is masked as water anyway.
MISSISSAUGA_BOUNDARY = (
    "https://geo.statcan.gc.ca/geo_wa/rest/services/2021/Digital_boundary_files/MapServer/9/query"
    "?where=CSDUID%3D%273521005%27&outFields=CSDUID,CSDNAME&outSR=4326&f=geojson")

# --- Settings ---------------------------------------------------------------
WORK_CRS = "EPSG:2952"        # NAD83(CSRS) / MTM zone 10: Toronto's own grid
CLIP_BUFFER_M = 100           # buffer around the two cities' outer boundary
WATER_MAX_M = 75.4            # below this = Lake Ontario / harbour surface (~75.0 m CGVD2013)
SIGMA_M = float(os.environ.get("SIGMA", 2.0))   # Gaussian sigma in metres (0 = none)
SIMPLIFY_M = 0.5              # Douglas-Peucker tolerance before tiling
MINZOOM, MAXZOOM = 10, 16     # 10 m from z10, 5 m from z13, 1 m from z15
Z5, Z1 = 13, 15
HILLSHADE_RES_M = 2.0
HILLSHADE_MAXZOOM = 16

AREAS = {
    # lon/lat bboxes, intersected with the two cities' boundary
    "test": (-79.505, 43.630, -79.400, 43.680),   # Humber to Christie Pits / Annex
    "border": (-79.640, 43.610, -79.540, 43.660),  # Etobicoke Creek, and where 2023 lidar meets 2015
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
    toronto = gpd.read_file(shp).to_crs(WORK_CRS).union_all()
    m = d / "mississauga-statcan.geojson"
    if not m.exists():
        print("downloading Mississauga boundary")
        urllib.request.urlretrieve(MISSISSAUGA_BOUNDARY, m)
    mississauga = gpd.read_file(m).to_crs(WORK_CRS).union_all()
    # The two files draw their shared line a few metres apart: close the slivers.
    cover = toronto.union(mississauga).buffer(50).buffer(-50).union(toronto).union(mississauga)
    for name, g in (("toronto", toronto), ("mississauga", mississauga), ("cover", cover)):
        gpd.GeoDataFrame(geometry=[g], crs=WORK_CRS).to_crs(4326).to_file(
            d / f"{name}.geojson", driver="GeoJSON")
    for area, bb in AREAS.items():
        clip = cover.buffer(CLIP_BUFFER_M)
        if bb:
            b = gpd.GeoSeries([box(*bb)], crs=4326).to_crs(WORK_CRS)[0]
            clip = clip.intersection(b)
        gpd.GeoDataFrame(geometry=[clip], crs=WORK_CRS).to_file(
            adir(area) / "clip.gpkg", driver="GPKG")
        print(area, "clip area km2:", round(clip.area / 1e6, 1))


# --- 1. Fetch + mosaic ------------------------------------------------------
def copy_blocks(clip_3979, dst_path: Path, threads=32):
    """Download the 512x512 blocks of the HRDEM COG that intersect clip_3979.

    The mosaic is a 500 km x 500 km Float32 COG; the two cities need about 4 GB of it.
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
         "-n", "Toronto and Mississauga 1 m contours", "-N", "1 m contours from NRCan HRDEM 1 m DTM (OGL-Canada)",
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
    # Drop the lake, so the basemap's water shows instead of a grey slab out to the city limits.
    import rasterio
    with rasterio.open(dem2, "r+") as r:
        for _, w in r.block_windows(1):
            z = r.read(1, window=w)
            if ((z != r.nodata) & (z < WATER_MAX_M)).any():
                z[z < WATER_MAX_M] = r.nodata
                r.write(z, 1, window=w)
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


# --- 6b. 3D terrain (raster-dem) --------------------------------------------
# Small terrain-RGB tiles for MapLibre's exaggerated 3D view. Built straight
# from the HRDEM mosaic's 4 m overview (no 1 m download needed). Elevations are
# stored relative to the lake (~75 m) and ramp down to 0 a little outside the
# city, so the edge of the tiles (where MapLibre assumes 0) has no cliff.
TERRAIN_MAXZOOM = 13          # 512 px tiles: ~7 m/px at Toronto's latitude
TERRAIN_MINZOOM = 8
TERRAIN_TILE = 512
TERRAIN_BASE_M = 75.0         # subtracted so the lake sits at 0
TERRAIN_RAMP_M = 2500.0       # fade to 0 over this distance outside the city
TERRAIN_STEP_M = 0.1          # vertical precision (Mapbox terrain-RGB unit)


def terrain(args):
    import math, sqlite3, io
    import numpy as np, rasterio, geopandas as gpd
    from rasterio.features import rasterize
    from scipy.ndimage import distance_transform_edt, gaussian_filter
    from PIL import Image

    d = adir("city")
    if not (BUILD / "boundary" / "cover.geojson").exists():
        boundary(args)
    city = gpd.read_file(BUILD / "boundary" / "cover.geojson").to_crs(3857)
    R = 20037508.342789244
    z, T = TERRAIN_MAXZOOM, TERRAIN_TILE
    res = 2 * R / (2 ** z * T)
    x0, y0, x1, y1 = city.total_bounds
    pad = TERRAIN_RAMP_M / math.cos(math.radians(43.7)) + 2 * res * T   # web-mercator metres
    tx0 = int((x0 - pad + R) // (res * T)); tx1 = int((x1 + pad + R) // (res * T))
    ty0 = int((R - (y1 + pad)) // (res * T)); ty1 = int((R - (y0 - pad)) // (res * T))
    nx, ny = tx1 - tx0 + 1, ty1 - ty0 + 1
    te = (-R + tx0 * T * res, R - (ty1 + 1) * T * res, -R + (tx1 + 1) * T * res, R - ty0 * T * res)
    raw = d / "terrain_3857.tif"
    if not raw.exists():
        run(["gdalwarp", "-q", "-overwrite", "-t_srs", "EPSG:3857", "-te", *te,
             "-ts", nx * T, ny * T, "-ovr", 1, "-r", "average", "-dstnodata", -32767,
             "-wo", "NUM_THREADS=ALL_CPUS", "-multi", "-co", "COMPRESS=ZSTD", "-co", "TILED=YES",
             HRDEM_DTM, raw])
    with rasterio.open(raw) as src:
        h = src.read(1).astype("float32")
        tr = src.transform
    h[(h < -1000) | ~np.isfinite(h)] = TERRAIN_BASE_M
    h = gaussian_filter(h, 0.7)
    # Distance (true metres) outside the city, for the edge ramp.
    inside = rasterize([(g, 1) for g in city.geometry], out_shape=h.shape, transform=tr, dtype="uint8")
    dist = (distance_transform_edt(inside == 0) * (res * math.cos(math.radians(43.7)))).astype("float32")
    del inside
    t = np.clip(1 - dist / TERRAIN_RAMP_M, 0, 1)
    w = t * t * (3 - 2 * t)
    h = np.clip((h - TERRAIN_BASE_M) * w, 0, None)

    mb = d / "terrain.mbtiles"
    mb.unlink(missing_ok=True)
    db = sqlite3.connect(mb)
    db.executescript("CREATE TABLE metadata (name text, value text);"
                     "CREATE TABLE tiles (zoom_level integer, tile_column integer, tile_row integer, tile_data blob);")
    lon = lambda x: x / R * 180
    lat = lambda y: math.degrees(math.atan(math.sinh(y / R * math.pi)))
    meta = {"name": "terrain", "format": "webp", "type": "baselayer", "encoding": "mapbox",
            "minzoom": TERRAIN_MINZOOM, "maxzoom": z,
            "bounds": f"{lon(te[0]):.5f},{lat(te[1]):.5f},{lon(te[2]):.5f},{lat(te[3]):.5f}"}   # attribution is in the page already
    db.executemany("INSERT INTO metadata VALUES (?,?)", [(k_, str(v)) for k_, v in meta.items()])
    n = 0
    level, ox, oy = h, tx0, ty0     # array and the tile x/y of its top-left corner
    for zz in range(z, TERRAIN_MINZOOM - 1, -1):
        v = np.round((level + 10000) / TERRAIN_STEP_M).astype("uint32")
        rgb = np.dstack([(v >> 16) & 255, (v >> 8) & 255, v & 255]).astype("uint8")
        for j in range(level.shape[0] // T):
            for i in range(level.shape[1] // T):
                tile = rgb[j * T:(j + 1) * T, i * T:(i + 1) * T]
                if not level[j * T:(j + 1) * T, i * T:(i + 1) * T].any():
                    continue   # all zero: MapLibre assumes 0 for missing tiles anyway
                buf = io.BytesIO()
                Image.fromarray(tile).save(buf, "WEBP", lossless=True, quality=100, method=6)
                X, Y = ox + i, oy + j
                db.execute("INSERT INTO tiles VALUES (?,?,?,?)", (zz, X, 2 ** zz - 1 - Y, buf.getvalue()))
                n += 1
        if zz > TERRAIN_MINZOOM:
            # Pad with zeros so the array starts and ends on even tiles, then halve.
            l, tp = (ox % 2) * T, (oy % 2) * T
            r = ((level.shape[1] // T + ox % 2) % 2) * T
            b = ((level.shape[0] // T + oy % 2) % 2) * T
            level = np.pad(level, ((tp, b), (l, r)))
            level = level.reshape(level.shape[0] // 2, 2, level.shape[1] // 2, 2).mean(axis=(1, 3))
            ox, oy = ox // 2, oy // 2
    db.commit(); db.close()
    out = d / "terrain.pmtiles"
    out.unlink(missing_ok=True)
    run(["pmtiles", "convert", mb, out])
    mb.unlink()
    print(f"terrain.pmtiles: {n} tiles, {out.stat().st_size / 1e6:.1f} MB")


# --- 7. Cycling network gradients ----------------------------------------
GRADE_STEP_M = 2.0        # profile sample spacing
GRADE_PROFILE_SMOOTH_M = 10.0   # moving average along the line
GRADE_PIECE_M = 50.0      # target length of coloured pieces
BRIDGE_WINDOW_M = 600.0   # longest bridge span we try to detect (Leaside, Bloor ~500 m)
BRIDGE_EXTEND_M = 250.0   # look this far past each end, along the line's heading
BRIDGE_MIN_DEPTH_M = 4.0  # dip under the deck that suggests a bridge
BRIDGE_WALL_GRADE = 0.25  # steepest 15 m of the dip; ravine walls are, streets are not
BRIDGE_LOOKAHEAD_M = 20.0  # climb past ledges/flat spots shorter than this on a wall
BRIDGE_WALL_START = 0.12   # 10 m slope that marks a ravine wall under a deck
BRIDGE_CLIMB_GRADE = 0.08  # keep climbing to the deck while steeper than this
BRIDGE_MAX_DECK_GRADE = 0.06  # bridge decks are close to level
UNDERPASS_WINDOW_M = 100.0     # widest overpass embankment cut from under a route
UNDERPASS_MIN_HEIGHT_M = 2.0   # hump above the road that suggests an overpass


def _climb(z, i, d, m, step, grade=None):
    """From i, walk in direction d (+1/-1) up a ravine wall to its top.

    Each move jumps to the highest sample within the next m samples, as long
    as that sample is more than BRIDGE_CLIMB_GRADE above the current one
    (averaged over the jump), so short flat bits
    on the wall are stepped over.
    """
    import numpy as np

    n = len(z)
    while True:
        lo, hi = (i - m, i) if d < 0 else (i + 1, i + m + 1)
        lo, hi = max(0, lo), min(n, hi)
        if lo >= hi:
            return i
        seg = z[lo:hi]
        j = lo + int(np.argmax(seg))
        if z[j] <= z[i] + (grade or BRIDGE_CLIMB_GRADE) * abs(j - i) * step:
            return i
        i = j


def _span_walls(z, g, step):
    """Bridge ends for dip g: the tops of its outermost ravine walls.

    Islands, rail beds and roads under a long viaduct stay inside the span.
    From the first and last steep 10 m stretch, climb on up to the deck level,
    looking BRIDGE_LOOKAHEAD_M ahead rather than one sample, so a ledge or
    flat pair of samples halfway up the wall doesn't end the climb (Bloor
    Viaduct's west end stopped 30 m short like that: a false 24 % ramp). The
    climb grade sits above ordinary approach-road grades, so it stops at the
    deck instead of running on up the valley road.
    """
    import numpy as np

    n = len(z)
    k = max(1, int(10 / step))
    lo, hi = max(0, g[0] - k), min(n - 1, g[-1] + k)
    sl = np.abs(z[lo + k:hi + 1] - z[lo:hi + 1 - k]) / (k * step)
    steep = np.flatnonzero(sl > BRIDGE_WALL_START)
    if not steep.size:
        return None, None
    m = max(1, int(BRIDGE_LOOKAHEAD_M / step))
    return (_climb(z, lo + steep[0], -1, m, step),
            _climb(z, lo + steep[-1] + k, +1, m, step))


def _span_climb(z, g, step):
    """Original rule: from the dip's edges, climb sample by sample while > 3 %."""
    a, b = g[0], g[-1]
    n = len(z)
    while a > 0 and z[a - 1] > z[a] + 0.03 * step: a -= 1
    while b < n - 1 and z[b + 1] > z[b] + 0.03 * step: b += 1
    return a, b


def _bridge_fill(z, step, window=BRIDGE_WINDOW_M, min_depth=BRIDGE_MIN_DEPTH_M):
    """Replace bridge dips with a straight deck.

    The DTM is bare earth, so a bridge over a ravine looks like a plunge to the
    valley floor and back. A dip is treated as a bridge when it is more than
    BRIDGE_MIN_DEPTH_M below a chord no longer than BRIDGE_WINDOW_M AND its walls
    are steeper than BRIDGE_WALL_GRADE (real streets and trails never are).
    """
    import numpy as np

    n = len(z)
    w = int(0.7 * window / step)   # search window on each side
    fill = z.copy()
    for i in range(n):
        lo, hi = max(0, i - w), min(n, i + w + 1)
        left, right = z[lo:i + 1], z[i:hi]
        a = lo + int(np.argmax(left)); b = i + int(np.argmax(right))
        if a == i or b == i:
            continue
        chord = z[a] + (z[b] - z[a]) * (i - a) / (b - a)
        if chord > fill[i]:
            fill[i] = chord
    depth = fill - z
    out = z.copy()
    bridged = np.zeros(n, bool)
    run = np.flatnonzero(depth > min_depth)
    if run.size:
        groups = np.split(run, np.flatnonzero(np.diff(run) > 1) + 1)
        for g in groups:
            # Two ways to find the bridge ends; keep the longest span that
            # looks like a bridge (each one misses some bridges on its own).
            best = None
            for walls, (a, b) in ((1, _span_walls(z, g, step)), (0, _span_climb(z, g, step))):
                if a is None or (b - a) * step > window or b - a < 2:
                    continue
                if walls and abs(z[b] - z[a]) > BRIDGE_MAX_DECK_GRADE * (b - a) * step:
                    continue   # a ramp up a hillside, not a bridge deck
                deck = z[a] + (z[b] - z[a]) * (np.arange(a, b + 1) - a) / (b - a)
                if (deck - z[a:b + 1]).max() < min_depth:
                    continue
                k = max(2, int(15 / step))
                seg = z[a:b + 1]
                wall = (np.abs(seg[k:] - seg[:-k]).max() / (k * step)) if len(seg) > k else 0
                if wall > BRIDGE_WALL_GRADE and (best is None or b - a > best[1] - best[0]):
                    best = (a, b, deck)
            if best:
                a, b, deck = best
                out[a:b + 1] = np.maximum(z[a:b + 1], deck)
                bridged[a:b + 1] = True
    return out, bridged


def cycling_network():
    """Both cities' existing cycling routes, as name, type and one line per row."""
    import geopandas as gpd
    import pandas as pd
    from shapely import line_merge

    src_gpkg = BUILD / "cycling-network-2952.gpkg"
    if not src_gpkg.exists():
        print("downloading Cycling Network")
        urllib.request.urlretrieve(CYCLING_NETWORK_GPKG, src_gpkg)
    toronto = gpd.read_file(src_gpkg).to_crs(WORK_CRS)
    toronto = toronto.rename(columns={"STREET_NAME": "name", "INFRA_HIGHORDER": "type"})

    src_json = BUILD / "mississauga-cycling-network.geojson"
    if not src_json.exists():
        print("downloading Mississauga cycling network")
        urllib.request.urlretrieve(MISSISSAUGA_CYCLING, src_json)
    if json.loads(src_json.read_text(encoding="utf-8")).get("properties", {}).get("exceededTransferLimit"):
        sys.exit("Mississauga cycling network: more routes than one request returns")
    miss = gpd.read_file(src_json).to_crs(WORK_CRS)
    # Built routes only ("Existing - Upgrade" is built, with a better facility planned).
    # Two are Toronto's, on Eglinton, and already in its file.
    miss = miss[miss.Status.isin(["Existing", "Existing - Upgrade"]) & (miss.Jurisdictn != "Toronto")]
    miss = miss.rename(columns={"Exist_Type": "type"})
    # "Connector (Culham Trail)" -> "Culham Trail connector"; "ORT 7" -> "Off-road trail 7"
    miss["name"] = (miss.Location.fillna("").str.strip()
                    .str.replace(r"^Connector \((.+)\)$", r"\1 connector", regex=True)
                    .str.replace(r"^ORT (\d+)", r"Off-road trail \1", regex=True))
    nets = []
    for city, net in (("Toronto", toronto), ("Mississauga", miss)):
        net = net[["name", "type", "geometry"]].assign(city=city).explode(index_parts=False)
        nets.append(net[net.length > 5].assign(joined=None))
    # Mississauga splits some routes partway across a bridge (Burnhamthorpe at the
    # Credit). `joined` is the whole line a route is part of, where pieces of the same
    # street or trail meet end to end, so bike_grades can see such a bridge whole.
    m = nets[1].reset_index(drop=True)
    for _, g in m.groupby(["name", "type"]):
        whole = line_merge(g.union_all())
        for line in getattr(whole, "geoms", [whole]):
            part = g.index[g.within(line.buffer(0.1))]
            if len(part) > 1:
                m.loc[part, "joined"] = line
    nets[1] = m
    return pd.concat(nets, ignore_index=True)


def bike_grades(args):
    """Colour each piece of the two cities' cycling networks by its average grade."""
    import geopandas as gpd
    import numpy as np
    import rasterio
    from shapely.geometry import LineString
    from shapely.ops import substring

    d = adir("city")
    dem_path = d / "dtm_smooth.tif"
    net = cycling_network()
    k = max(1, int(round(GRADE_PROFILE_SMOOTH_M / GRADE_STEP_M)))
    kernel = np.ones(k) / k
    rows = []
    with rasterio.open(dem_path) as dem:
        def clean_profiles(line):
            """Sample a line: distances, points, and its two cleaned (heights, bridged) profiles."""
            L = line.length
            s = np.append(np.arange(0, L, GRADE_STEP_M), L)
            pts = [line.interpolate(v) for v in s]
            # Extend straight out past both ends, so a bridge that is its own
            # segment still has its abutments inside the profile.
            def heading(p, q):
                v = np.array([q.x - p.x, q.y - p.y]); n = np.linalg.norm(v)
                return v / n if n else np.zeros(2)
            h0 = heading(line.interpolate(min(10, L)), pts[0])
            h1 = heading(line.interpolate(max(L - 10, 0)), pts[-1])
            ext = np.arange(GRADE_STEP_M, BRIDGE_EXTEND_M + 1e-6, GRADE_STEP_M)
            pre = [(pts[0].x + h0[0] * e, pts[0].y + h0[1] * e) for e in ext[::-1]]
            post = [(pts[-1].x + h1[0] * e, pts[-1].y + h1[1] * e) for e in ext]
            xy = pre + [(p.x, p.y) for p in pts] + post
            z = np.array([v[0] for v in dem.sample(xy)], float)
            valid = z > -1000
            if valid[len(pre):len(pre) + len(pts)].sum() < 2:
                return s, pts, []
            idx = np.arange(len(z))
            z = np.interp(idx, idx[valid], z[valid])
            # Two clean-ups of the bare-earth profile:
            #  A. bridges only: fill ravine dips under decks;
            #  B. first cut overpass humps (a road under a rail or highway
            #     bridge, where the lidar ground keeps the embankment across
            #     the road: Bay, Yonge, Ellis, Eglinton E underpasses) with the
            #     same dip test on the flipped profile over short spans, then
            #     fill bridges.
            # Each one breaks a few places the other gets right (a bridge deck
            # left in the lidar looks like a hump; an overpass hump looks like
            # a bridge abutment), so each piece takes whichever profile climbs
            # less over it: both only ever remove artefacts.
            core = slice(len(pre), len(pre) + len(pts))
            cut = -_bridge_fill(-z, GRADE_STEP_M, UNDERPASS_WINDOW_M, UNDERPASS_MIN_HEIGHT_M)[0]
            profiles = []
            for zz0 in (z, cut):
                zf, br = _bridge_fill(zz0, GRADE_STEP_M)
                zf, br = zf[core], br[core]
                if len(zf) > k:
                    zp = np.pad(zf, (k // 2, k - 1 - k // 2), mode="edge")
                    zf = np.convolve(zp, kernel, mode="valid")
                profiles.append((zf, br))
            return s, pts, profiles

        joined = {}
        for _, r in net.iterrows():
            line = r.geometry
            L = line.length
            s, pts, profiles = clean_profiles(line)
            if not profiles:
                continue
            if r.joined is not None:
                # Same route seen as part of a longer line; one more pair of candidates.
                if r.joined.wkb not in joined:
                    joined[r.joined.wkb] = clean_profiles(r.joined)
                sj, _, pj = joined[r.joined.wkb]
                at = np.array([r.joined.project(p) for p in pts])
                profiles = profiles + [(np.interp(at, sj, zf), np.interp(at, sj, br) > 0.5) for zf, br in pj]
            npieces = max(1, int(round(L / GRADE_PIECE_M)))
            edges = np.linspace(0, L, npieces + 1)
            for a, b in zip(edges[:-1], edges[1:]):
                sel = (s >= a) & (s <= b)
                z, bridged = min(profiles, key=lambda p: np.abs(np.diff(p[0][sel])).sum())
                za, zb = np.interp([a, b], s, z)
                # steepest 20 m within the piece, so short ramps still show
                ss, zz = s[sel], z[sel]
                m = max(1, int(20 / GRADE_STEP_M))
                steep = (np.max(np.abs(zz[m:] - zz[:-m])) / (m * GRADE_STEP_M)
                         if len(zz) > m else abs(zb - za) / max(b - a, 1e-6))
                rows.append({
                    "grade": round(100 * abs(zb - za) / max(b - a, 1e-6), 1),
                    "max_grade": round(100 * steep, 1),
                    "up": 1 if zb > za else 0,      # 1 = uphill in line direction
                    "bridge": int(bridged[sel].any()),
                    "name": r["name"] or "",
                    "type": r["type"] or "",
                    "city": r["city"],
                    "geometry": substring(line, a, b),
                })
    out = gpd.GeoDataFrame(rows, crs=WORK_CRS).to_crs(4326)
    fgb = d / "bike_grades.fgb"
    if fgb.exists():
        fgb.unlink()
    out.to_file(fgb, driver="FlatGeobuf")
    pm = d / "bike_grades.pmtiles"
    run(["tippecanoe", "-q", "-f", "-o", pm, "-l", "bike", "-Z", 10, "-z", 16,
         "-T", "grade:float", "-T", "max_grade:float", "-T", "up:int", "-T", "bridge:int",
         "--no-feature-limit", "--no-tile-size-limit", "--buffer=8", "-x", "city",
         "-n", "Toronto and Mississauga cycling network gradients", fgb])
    bins = [0, 2, 4, 6, 9, 999]
    stats = {}
    for city, g in out.to_crs(WORK_CRS).groupby("city"):
        km = g.length / 1000
        stats[city] = {"pieces": len(g), "km": round(float(km.sum()), 1),
                       "km_by_grade": {f"{lo}-{hi}%": round(float(km[(g.grade >= lo) & (g.grade < hi)].sum()), 1)
                                       for lo, hi in zip(bins[:-1], bins[1:])},
                       "bridged_pieces": int(g.bridge.sum())}
    print(json.dumps({**stats, "pmtiles_mb": round(pm.stat().st_size / 1e6, 2)}, indent=2))


# --- Smoothing comparison crops -------------------------------------------
# People and projects named in the Lost Rivers "sourcelaye" field compiled the
# lines; they aren't maps, so the readout leaves them out of "traced from".
_LR_PEOPLE = ("Daniel Spring", "John Wilson", "Lost Rivers", "Byron Moldofsky", "Bill Lewis")
_LR_RENAME = {"NTS": "federal topo maps", "Speight and Van Nostrand": "Speight & Van Nostrand",
              "Gehle and Fawkes": "Gehle & Fawkes", "Goads": "Goad's", "McMurrich1882": "McMurrich 1882",
              "Toronto air photos": "air photos", "City Engineers Office": "City Engineer's Office",
              "Toronto City Engineer's Office": "City Engineer's Office"}


def lost_river_sources(raw: str) -> tuple[str, str, int]:
    """'Daniel Spring, Gehle 1868 (check last date)/NTS' -> ('Gehle 1868, federal topo maps', name, inferred)."""
    import re
    raw = raw or ""
    inferred = int("inferred" in raw.lower())
    name = ""
    maps: list[str] = []
    for part in re.split(r"[/,;]", re.sub(r"\(check[^)]*\)", "", raw)):
        part = re.sub(r"\s+", " ", part).strip()
        if part.startswith("CL_WGS84"):          # City hydro layer, often with the creek's name
            rest = part.removeprefix("CL_WGS84").strip(" -")
            for m in ("Coleman", "Gehle and Fawkes 1868", "NTS Coleman", "NTS"):
                if rest.endswith(m) and rest != m:
                    maps.append(m.replace("NTS Coleman", "Coleman"))
                    rest = rest[: -len(m)].strip(" -")
            if rest and not rest.lower().startswith("trib") and rest != "Coleman":
                name = name or rest.replace(" W Branch", " West Branch")
            elif rest == "Coleman":
                maps.append("Coleman")
            continue
        for who in _LR_PEOPLE:
            part = part.replace(who, "").strip(" -")
        part = re.sub(r"^(Inferred|uncertain|date estimated|local estimated end date|Lavender Ck UTM)\b[ ,-]*", "", part).strip(" -")
        part = re.sub(r"\s*-?\s*(Inferred|uncertain|date estimated)$", "", part).strip(" -")
        if "Lavender Ck" in raw:
            name = name or "Lavender Creek"
        if "Distillery Stream" in part:
            name = name or "Distillery Stream"
            part = part.replace("Distillery Stream", "").strip()
        if not part or part.lower() in ("inferred", "uncertain"):
            continue
        for k, v in _LR_RENAME.items():
            part = re.sub(rf"\b{re.escape(k)}\b", v, part) if k not in ("NTS",) else (v if part == k else part.replace("NTS ", v + ", "))
        for piece in part.split(", "):
            if piece and piece not in maps:
                maps.append(piece)
    maps = [_LR_RENAME.get(m, m).replace("Gehle and Fawkes", "Gehle & Fawkes") for m in maps]
    return ", ".join(dict.fromkeys(maps)), name, inferred


def lost_rivers(args):
    """Buried creeks ("lost rivers") and the 1882 shoreline as one small GeoJSON."""
    import tarfile
    import zipfile as zf
    import geopandas as gpd
    import pandas as pd

    gdb = BUILD / "lost_rivers" / "LR_Toronto_Composite.gdb"
    if not gdb.exists():
        gdb.parent.mkdir(parents=True, exist_ok=True)
        tar = gdb.parent / "LR_Toronto_Composite.gdb.tar"
        print("downloading Lost Rivers geodatabase (Borealis)")
        urllib.request.urlretrieve(LOST_RIVERS_GDB_TAR, tar)
        with tarfile.open(tar) as t:
            t.extractall(gdb.parent, filter="data")
        with zf.ZipFile(gdb.parent / "LR_Toronto_Composite.gdb.zip") as z:
            z.extractall(gdb.parent)

    def year(v):
        try:
            v = int(v)
        except (TypeError, ValueError):
            return 0
        return v if 1700 < v < 2100 else 0

    r = gpd.read_file(gdb, layer=LOST_RIVERS_LAYER).to_crs(WORK_CRS)
    r = r[r.geometry.notna() & ~r.geometry.is_empty]
    out = []
    for _, f in r.iterrows():
        yrs = [y for y in (year(f.map1date), year(f.map2date), year(f.map3date)) if y]
        last = year(f.lastNTS)
        src, name, inferred = lost_river_sources(str(f.sourcelaye or ""))
        out.append({"kind": "surface" if last >= 2000 else "buried",
                    "first": min(yrs) if yrs else 0,
                    "last": last if last < 2000 else 0,
                    "sources": src, "name": name, "inferred": inferred,
                    "documented": int(f.lostrivers == 1), "geometry": f.geometry})
    rivers = gpd.GeoDataFrame(out, crs=WORK_CRS)

    sh = gpd.read_file(gdb, layer=SHORELINE_LAYER).to_crs(WORK_CRS)
    sh = gpd.GeoDataFrame({"kind": "shore1882", "first": 1882, "last": 0, "sources": "",
                           "name": "", "inferred": 0, "documented": 0,
                           "geometry": sh.geometry.union_all()}, index=[0], crs=WORK_CRS)

    g = pd.concat([rivers, sh], ignore_index=True)
    g["geometry"] = g.geometry.simplify(1.0)
    g = g.explode(index_parts=False)
    # The shoreline file also traces its own map frame: straight sides of 800 m to 45 km. No real stretch is over 600 m.
    from shapely.geometry import LineString, MultiLineString
    def unframe(line):
        runs, c = [[line.coords[0]]], list(line.coords)
        for p, q in zip(c, c[1:]):
            if math.dist(p[:2], q[:2]) > 700:
                runs.append([q])
            else:
                runs[-1].append(q)
        return MultiLineString([LineString(r) for r in runs if len(r) > 1])
    shore = g.kind == "shore1882"
    g.loc[shore, "geometry"] = g[shore].geometry.apply(unframe)
    g = g[~g.is_empty].explode(index_parts=False)
    g = g[g.length > 2].to_crs("EPSG:4326")
    dst = ROOT / "site" / "data" / "lost_rivers.geojson"
    dst.parent.mkdir(parents=True, exist_ok=True)
    gj = json.loads(g.to_json(drop_id=True))
    for f in gj["features"]:
        f["geometry"]["coordinates"] = [[round(x, 6), round(y, 6)] for x, y, *_ in
                                        f["geometry"]["coordinates"]]
    dst.write_text(json.dumps(gj, separators=(",", ":")))
    b = rivers[rivers.kind == "buried"]
    print(f"{len(b)} buried pieces, {b.length.sum() / 1000:.0f} km; "
          f"{(rivers.kind == 'surface').sum()} still on the surface; "
          f"{dst.stat().st_size / 1e6:.2f} MB -> {dst}")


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


# --- 9. Place search index -------------------------------------------------
# A static, sharded index so the page can find an address, a street corner or
# a named place without a geocoding service. index.json (street and place
# names, ~0.12 MB gzipped) loads when the search opens; one shard per search
# (~50 KB gzipped) holds the house numbers and corners for those streets.
SEARCH_SHARDS = 64
Q_LON, Q_LAT = -79.70, 43.55          # coordinates stored as integer 1e-5 deg offsets


def city_limits(args):
    """site/data/search/city.json: Toronto's outline and the whole map's, for "which city is this"."""
    import geopandas as gpd

    if not (BUILD / "boundary" / "cover.geojson").exists():
        boundary(args)

    def rings(name):
        g = gpd.read_file(BUILD / "boundary" / f"{name}.geojson").to_crs(WORK_CRS).union_all()
        g = gpd.GeoSeries([g.simplify(25)], crs=WORK_CRS).to_crs(4326)[0]
        return [[[round((x - Q_LON) * 1e5), round((y - Q_LAT) * 1e5)] for x, y in p.exterior.coords]
                for p in getattr(g, "geoms", [g])]

    out = ROOT / "site" / "data" / "search" / "city.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"origin": [Q_LON, Q_LAT], "scale": 1e5, "rings": rings("toronto"),
                               "cover": rings("cover")}, separators=(",", ":")), encoding="utf-8")
    print(f"city.json: {out.stat().st_size / 1e3:.0f} KB")


MISS_SUFFIX = {"CIR": "Crcl", "PKY": "Pkwy", "TERR": "Ter", "TR": "Trl", "GROV": "Grv", "GATE": "Gt", "COMM": "Common",
               "RDGE": "Ridge", "MANR": "Manor", "CROS": "Crossing"}      # the rest already match Toronto's


def title_case(name):
    """MCCRACKEN'S GLEN -> McCracken's Glen, O'NEIL -> O'Neil, BOB-O-LINK -> Bob-O-Link."""
    import re

    t = re.sub(r"[A-Z]+", lambda m: m[0].capitalize(), name.upper())
    t = re.sub(r"\bMc([a-z])", lambda m: "Mc" + m[1].upper(), t)
    return re.sub(r"'(S|T)\b", lambda m: m[0].lower(), t)


def mississauga_layer(name, fields):
    """Every feature of one of Mississauga's open data layers, kept in build/search/."""
    from concurrent.futures import ThreadPoolExecutor
    from urllib.parse import urlencode

    path = BUILD / "search" / f"mississauga-{name}.json"
    if not path.exists():
        print("downloading Mississauga", name)
        base = f"{MISSISSAUGA_LAYERS}/{name}/FeatureServer/0/query?"

        def get(**k):
            with urllib.request.urlopen(base + urlencode({"where": "1=1", **k}), timeout=120) as r:
                return json.load(r)
        count = get(returnCountOnly="true", f="json")["count"]
        with ThreadPoolExecutor(8) as ex:
            pages = list(ex.map(lambda o: get(outFields=fields, outSR=4326, orderByFields="FID", resultOffset=o,
                                              resultRecordCount=2000, f="geojson")["features"], range(0, count, 2000)))
        rows = [[f["properties"], f["geometry"]["coordinates"][:2]] for p in pages for f in p]
        if len(rows) != count:
            sys.exit(f"Mississauga {name}: got {len(rows)} of {count} rows")
        path.write_text(json.dumps(rows), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def mississauga_places(streets, places):
    """Add Mississauga's addresses and parks to streets and places; returns its corners as (street, street, lon, lat).

    Its streets and parks end in ", Mississauga", as many names are also in Toronto."""
    clean = lambda v: (v or "").strip()
    known = {}                        # the City's own spelling -> ours
    for p, (lon, lat) in mississauga_layer("Address", "STNO,STNAME,SUFFIX,DIRECTION"):
        name, suffix, way = clean(p["STNAME"]), clean(p["SUFFIX"]), clean(p["DIRECTION"])
        if not name or not clean(p["STNO"]):
            continue
        st = " ".join(x for x in (title_case(name), MISS_SUFFIX.get(suffix, suffix.capitalize()), way) if x) + ", Mississauga"
        known[" ".join(x for x in (name, suffix, way) if x)] = st
        streets.setdefault(st, {}).setdefault(clean(p["STNO"]).upper(), [lon, lat])
    for p, (lon, lat) in mississauga_layer("City_Parks", "LANDMARKNA"):
        name = clean(p["LANDMARKNA"])
        if name and "TO BE NAMED" not in name and "YET NAMED" not in name:
            places.setdefault(title_case(name) + ", Mississauga", []).append((lon, lat))
    out = []
    for p, (lon, lat) in mississauga_layer("StreetIntersectionNode", "INT_DESC"):
        at = sorted({known[x.strip()] for x in clean(p["INT_DESC"]).split("/") if x.strip() in known})
        out += [(a, b, lon, lat) for i, a in enumerate(at) for b in at[i + 1:]]
    return out


def search_index(args):
    import csv
    import statistics
    import geopandas as gpd

    d = BUILD / "search"
    d.mkdir(parents=True, exist_ok=True)
    for url, name in ((ADDRESS_POINTS_CSV, "addresses.csv"), (INTERSECTIONS_CSV, "intersections.csv")):
        if not (d / name).exists():
            print("downloading", name)
            urllib.request.urlretrieve(url, d / name)
    csv.field_size_limit(1 << 24)
    q = lambda lon, lat: [round((lon - Q_LON) * 1e5), round((lat - Q_LAT) * 1e5)]

    def point(geom):
        lon, lat = json.loads(geom)["coordinates"][0][:2]
        return lon, lat

    streets: dict[str, dict[str, list]] = {}      # street -> number -> [lon, lat]
    places: dict[str, list] = {}
    for r in csv.DictReader(open(d / "addresses.csv", encoding="utf-8")):
        st = r["LINEAR_NAME_FULL"].strip()
        if not st or st == "None":
            continue
        lon, lat = point(r["geometry"])
        num = r["ADDRESS_NUMBER"].strip()
        streets.setdefault(st, {}).setdefault(num, [lon, lat])
        for p in (r["PLACE_NAME_ALL"] or "").split(","):
            p = p.strip()
            if p and p != "None":
                places.setdefault(p, []).append((lon, lat))
    more = mississauga_places(streets, places)
    names = sorted(streets)
    sid = {s: i for i, s in enumerate(names)}

    corners: dict[int, dict[int, list]] = {}
    for r in csv.DictReader(open(d / "intersections.csv", encoding="utf-8")):
        parts = {p.strip() for p in r["INTERSECTION_DESC"].split("/")}
        ids = sorted(sid[p] for p in parts if p in sid)
        if len(ids) < 2:
            continue
        lon, lat = point(r["geometry"])
        for a in ids:
            for b in ids:
                if a != b:
                    corners.setdefault(a, {}).setdefault(b, q(lon, lat))

    for a, b, lon, lat in more:
        corners.setdefault(sid[a], {}).setdefault(sid[b], q(lon, lat))
        corners.setdefault(sid[b], {}).setdefault(sid[a], q(lon, lat))

    def natural(n):
        digits = "".join(ch for ch in n if ch.isdigit())
        return (int(digits) if digits else 0, n)

    shards = [{} for _ in range(SEARCH_SHARDS)]
    for i, s in enumerate(names):
        pts = streets[s]
        lons = [p[0] for p in pts.values()]
        lats = [p[1] for p in pts.values()]
        a = []
        for n in sorted(pts, key=natural):
            a += [n, *q(*pts[n])]
        c = []
        for b, xy in sorted(corners.get(i, {}).items()):
            c += [b, *xy]
        shards[i % SEARCH_SHARDS][i] = {"m": q(statistics.median(lons), statistics.median(lats)), "a": a, "c": c}

    out = ROOT / "site" / "data" / "search"
    out.mkdir(parents=True, exist_ok=True)
    plc = sorted([p, *q(sum(x for x, _ in v) / len(v), sum(y for _, y in v) / len(v))]
                 for p, v in places.items())
    idx = {"origin": [Q_LON, Q_LAT], "scale": 1e5, "shards": SEARCH_SHARDS,
           "streets": names,
           "places": [v for p in plc for v in p]}
    js = lambda o: json.dumps(o, separators=(",", ":"), ensure_ascii=False)
    (out / "index.json").write_text(js(idx), encoding="utf-8")
    city_limits(args)
    for k, sh in enumerate(shards):
        (out / f"{k}.json").write_text(js(sh), encoding="utf-8")
    total = sum(f.stat().st_size for f in out.iterdir())
    print(f"{len(names)} streets, {sum(len(v) for v in streets.values())} addresses, "
          f"{len(plc)} places, {sum(len(v) for v in corners.values()) // 2} corners; "
          f"index {(out / 'index.json').stat().st_size / 1e6:.2f} MB, all {total / 1e6:.1f} MB -> {out}")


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
                                     "hillshade", "terrain", "report", "smoothing-crops", "bike-grades", "lost-rivers", "search-index", "city-limits", "all"])
    ap.add_argument("--area", default="test", choices=list(AREAS))
    ap.add_argument("--hillshade", action="store_true", help="also build hillshade in `all`")
    ap.add_argument("--keep-zxy", action="store_true", help="keep the z/x/y directory export")
    ap.add_argument("--sigmas", default="0,1,2,3", help="for smoothing-crops")
    args = ap.parse_args()
    fn = {"boundary": boundary, "fetch": fetch, "smooth": smooth, "contour": contour,
          "tiles": tiles, "hillshade": hillshade, "terrain": terrain, "report": report,
          "smoothing-crops": smoothing_crops, "bike-grades": bike_grades, "lost-rivers": lost_rivers, "search-index": search_index, "city-limits": city_limits,
          "all": all_steps}[args.step]
    fn(args)


if __name__ == "__main__":
    sys.exit(main())
