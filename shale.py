#!/usr/bin/env python3
"""Depth to shale in Toronto, from Ontario's open borehole records. Makes the map's shale layer:

  site/data/shale/contours.json   lines every 5 m: m 'd' depth below grade, m 'e' height above sea level; k 2 fair, 1 rough
  site/data/shale/tint.png        the depth bands as a picture (web mercator, bounds in grid.json)
  site/data/shale/grid.json       what the card reads: top of shale, how sure, till, how deep the holes go
  site/data/shale/holes.json      the holes that reach rock: [lng, lat, depth m, year or 0]

  python shale.py fetch           about 460 MB: both databases and the ground (needs mdbtools for mdb-export)
  python shale.py build           about 3 minutes
  python shale.py test            hides whole 500 m blocks of holes and predicts them from the rest

Sources (Open Government Licence - Ontario): the Ontario Borehole Database (1875-2012, mostly 1955-1971) and the
province's well records. Ground: NRCan HRDEM (Open Government Licence - Canada). Needs numpy, scipy, pandas, shapely,
pyproj, contourpy, pillow, rasterio (environment.yml).

How it works. The top of rock in a hole is the ground when it was drilled less the depth logged; where the old ground
height is missing or more than 15 m off today's, today's is used. A hole 8 m or more off its neighbours, where those
agree among themselves, is dropped. The rest are kriged as a height above sea level, and depth is today's ground less
that. Holes that stop in soil do not push the surface down: tried, and it made the test worse, because many deep logs
leave out the rock. They do take a place out of "fair" when they outnumber the holes that found rock."""
import base64, gzip, json, math, os, subprocess, sys, urllib.request, zipfile
import numpy as np

B, OUT = "build/shale", "site/data/shale"
URLS = {"boreholes.zip": "https://files.ontario.ca/opendata/ontario_borehole_database.zip",
        "wells.zip": "https://files.ontario.ca/moe_mapping/downloads/2Water/Well_Records/WWIS2_2026a.zip"}
TABLES = {"boreholes.zip": ["BOREHOLE_GEOCOLUMN", "BOREHOLE_GEOLOGY_STRATUM"], "wells.zip": ["tblBore_Hole", "tblFormation"]}
DTM = "/vsicurl/https://canelevation-dem.s3.ca-central-1.amazonaws.com/hrdem-mosaic-1m/8_2-mosaic-1m-dtm.tif"
X0, Y1, NX, NY, C = 608000, 4858000, 900, 660, 50          # the grid, UTM 17N, 50 m cells
ROCK_WORDS = ["bedrock", "shale", "limestone", "sandstone", "dolomite", "rock"]
ROCK_CODES = {str(c) for c in [*range(15, 23), 26, 36, 38, 41, 42, 45, 46, 47]}      # MAT1 in the well records
BANDS, COLOURS = [5, 10, 20, 30], [(199, 223, 240), (139, 186, 222), (77, 142, 196), (33, 94, 153), (14, 52, 99)]
WEST, SOUTH, EAST, NORTH = -79.66, 43.56, -79.08, 43.87    # the picture and the card's grid


# --- fetch ------------------------------------------------------------------------------------------------------------
def fetch():
    os.makedirs(B, exist_ok=True)
    for name, url in URLS.items():
        path = f"{B}/{name}"
        if not os.path.exists(path):
            print("downloading", url)
            urllib.request.urlretrieve(url, path + ".part"); os.replace(path + ".part", path)
        with zipfile.ZipFile(path) as z:
            db = f"{B}/{name[:-4]}.mdb"
            if not os.path.exists(db):
                with z.open(z.namelist()[0]) as src, open(db, "wb") as dst:
                    while chunk := src.read(1 << 22): dst.write(chunk)
        for t in TABLES[name]:
            with open(f"{B}/{t}.csv", "wb") as f: subprocess.run(["mdb-export", db, t], stdout=f, check=True)
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject, transform_bounds
    from rasterio.windows import from_bounds
    with rasterio.open(DTM, overview_level=3) as d:         # the 16 m overview
        w = from_bounds(*transform_bounds("EPSG:26917", d.crs, X0, Y1 - NY * C, X0 + NX * C, Y1, densify_pts=50), d.transform)
        w = w.round_offsets().round_lengths(); a = d.read(1, window=w)
        z = np.full((NY * 5, NX * 5), np.nan, "f4")
        reproject(np.where(a < -1000, np.nan, a), z, src_transform=d.window_transform(w), src_crs=d.crs, src_nodata=np.nan,
                  dst_transform=from_origin(X0, Y1, 10, 10), dst_crs="EPSG:26917", dst_nodata=np.nan, resampling=Resampling.bilinear)
    np.save(f"{B}/ground10.npy", z)


# --- the holes --------------------------------------------------------------------------------------------------------
def city():
    import shapely
    from pyproj import Transformer
    c = json.load(open("site/data/search/city.json")); (ox, oy), k = c["origin"], c["scale"]
    to = Transformer.from_crs(4326, 26917, always_xy=True).transform
    rings = [shapely.Polygon(np.c_[to(*(np.array(r) / k + [ox, oy]).T)]).buffer(0) for r in c["rings"]]
    out = rings[0]
    for r in rings[1:]: out = out.symmetric_difference(r)
    return out


def tops(layers, hole, top, bottom):
    """Top of the rock a hole ends in (nan if it ends in soil), and its deepest layer."""
    s = layers.sort_values([hole, top, bottom], kind="stable"); s = s.assign(soil=~s.rock)
    after = s.iloc[::-1].groupby(hole, sort=False).soil.cumsum().iloc[::-1]     # soil layers from here down
    return s[after == 0].groupby(hole)[top].min().rename("rock"), s.groupby(hole)[bottom].max().rename("maxd")


def load():
    import pandas as pd, shapely
    area = city(); z = np.load(f"{B}/ground10.npy")
    read = lambda t, **k: pd.read_csv(f"{B}/{t}.csv", low_memory=False, encoding_errors="replace", **k)
    def clip(d, x, y):
        d = d[(d[x] > X0) & (d[x] < X0 + NX * C) & (d[y] > Y1 - NY * C) & (d[y] < Y1)]
        d = d[shapely.contains_xy(area, d[x], d[y])].copy(); d["X"], d["Y"] = d[x], d[y]; return d
    b = read("BOREHOLE_GEOCOLUMN"); b = clip(b[(b.UTM_ZONE == 17) & (b.BH_TYPE == "Borehole")], "UTM_EAST", "UTM_NORTH").set_index("BH_ID")
    s = read("BOREHOLE_GEOLOGY_STRATUM"); s = s[s.BOREHOLE_ID.isin(b.index)].copy()
    mat = s.MATERIAL_1.fillna("").str.strip().str.lower(); s["rock"] = mat.isin(ROCK_WORDS); s["till"] = mat == "till"
    for t in tops(s, "BOREHOLE_ID", "TOP_DEPTH", "BOTTOM_DEPTH"): b[t.name] = t
    b["till"] = s[s.till].groupby("BOREHOLE_ID").TOP_DEPTH.min()
    b["depth"] = np.where(b.TOT_DEPTH > 0, b.TOT_DEPTH, b.maxd)
    b["year"] = pd.to_numeric(b.COMPL_YEAR, errors="coerce").where(lambda v: v > 1901)
    b = b.assign(x=b.X.round(), y=b.Y.round(), src=0, was=b.ORIG_ELEV).drop_duplicates(["x", "y", "depth"])
    w = read("tblBore_Hole", usecols=["BORE_HOLE_ID", "DATE_COMPLETED", "ZONE", "EAST83", "NORTH83", "UTMRC"])
    w = clip(w[(w.ZONE == 17) & w.UTMRC.isin([1, 2, 3, 4])], "EAST83", "NORTH83").set_index("BORE_HOLE_ID")     # placed within 100 m
    f = pd.concat(c[c.BORE_HOLE_ID.isin(w.index)] for c in read("tblFormation", chunksize=500000))
    k = f.FORMATION_END_DEPTH_UOM.map({"ft": .3048, "inch": .0254}).fillna(1)
    f = f.assign(t=f.FORMATION_TOP_DEPTH * k, e=f.FORMATION_END_DEPTH * k).dropna(subset=["t"])
    f["rock"] = f.MAT1.astype(str).str.replace(".0", "", regex=False).isin(ROCK_CODES)
    for t in tops(f, "BORE_HOLE_ID", "t", "e"): w[t.name] = t
    y = pd.to_datetime(w.DATE_COMPLETED, format="%m/%d/%y %H:%M:%S", errors="coerce").dt.year
    w = w[w.maxd.notna()].assign(depth=lambda d: d.maxd, year=y.where(y <= 2026, y - 100), src=1, was=np.nan, till=np.nan)
    cols = ["X", "Y", "rock", "depth", "till", "year", "src", "was"]
    d = pd.concat([b[cols], w[cols]], ignore_index=True)
    d["now"] = z[((Y1 - d.Y) / 10).astype(int), ((d.X - X0) / 10).astype(int)]; d = d[d.now.notna()]
    d["then"] = np.where((d.was > 70) & ((d.was - d.now).abs() < 15), d.was, d.now)
    j = np.random.default_rng(0).normal(0, .5, (len(d), 2)); d["jx"], d["jy"] = d.X + j[:, 0], d.Y + j[:, 1]     # no two in one spot
    rock = d[(d.rock > 0) & (d.rock < 150)].assign(e=lambda q: q.then - q.rock)
    soil = d[d.rock.isna() & (d.depth > 3) & (d.depth < 120)].assign(bottom=lambda q: q.then - q.depth)
    from scipy.spatial import cKDTree
    P = rock[["jx", "jy"]].values; dist, i = cKDTree(P).query(P, k=9)
    near = rock.e.values[i[:, 1:]]; med = np.median(near, 1); mad = np.median(np.abs(near - med[:, None]), 1)
    rock["bad"] = (np.abs(rock.e - med) > np.maximum(8, 5 * mad)) & (dist[:, 8] < 600)
    print(f"{len(rock)} holes reach rock, {rock.bad.sum()} dropped; {len(soil)} stop in soil")
    return rock, soil, d[(d.src == 0) & (d.depth >= 6)], area, z


# --- the surface ------------------------------------------------------------------------------------------------------
def krige(P, v, Q, k=20, reach=2500., nugget=5., sill=60., skip=0.):
    """Local ordinary kriging, exponential. skip: leave out holes nearer than this (for testing)."""
    from scipy.spatial import cKDTree
    dist, idx = cKDTree(P).query(Q, k=k + (60 if skip else 0)); out = np.empty(len(Q))
    cov = lambda h: sill * np.exp(-3 * h / reach)
    for s in range(0, len(Q), 4000):
        D, I = dist[s:s + 4000], idx[s:s + 4000]
        if skip:
            o = np.argsort(np.where(D < skip, 1e9 + D, D), axis=1, kind="stable")[:, :k]
            D, I = np.take_along_axis(D, o, 1), np.take_along_axis(I, o, 1)
        A = np.ones((len(I), k + 1, k + 1)); A[:, k, k] = 0; p = P[I]
        A[:, :k, :k] = cov(np.linalg.norm(p[:, :, None] - p[:, None], axis=3)); A[:, range(k), range(k)] += nugget
        b = np.ones((len(I), k + 1)); b[:, :k] = cov(D)
        out[s:s + 4000] = (np.linalg.solve(A, b[..., None])[:, :k, 0] * v[I]).sum(1)
    return out


def model(rock, soil):
    """-> f(points): top of rock, and 2 fair, 1 rough, 0 too few holes"""
    from scipy.spatial import cKDTree
    P, v, S = rock[["jx", "jy"]].values, rock.e.values, soil[["jx", "jy"]].values
    miss = np.abs(v - krige(P, v, P, skip=100)); T = cKDTree(P)
    past = cKDTree(S[soil.bottom.values < krige(P, v, S) - 5])           # soil holes well past where rock should be
    def f(Q):
        dist, i = T.query(Q, k=25); near = dist[:, 0]; ok = dist < 1500
        local = np.array([np.quantile(miss[a[m]], .8) if m.sum() >= 8 else 99 for a, m in zip(i, ok)])
        err = np.maximum(np.interp(near, [50, 150, 275, 425, 750, 2000], [2.2, 2.9, 3.8, 8.2, 14, 30]), local)
        n = (dist <= 500).sum(1); count = lambda t: np.array([len(q) for q in t.query_ball_point(Q, 150)])
        doubt = count(past); fair = (near <= 350) & (n >= 4) & (err <= 5) & ~((doubt >= 2) & (doubt > count(T)))
        return krige(P, v, Q), np.where(fair, 2, np.where((near <= 500) & (n >= 2) & (err <= 10), 1, 0))
    return f


def test():
    import pandas as pd
    rock, soil, *_ = load()
    block = pd.factorize((rock.X // 500).astype(int) * 100003 + (rock.Y // 500).astype(int))[0]; miss, cls = [], []
    for seed in range(1, 6):                                 # five different splits: one alone moves "rough" by a metre or so
        fold = np.random.default_rng(seed).permutation(block.max() + 1)[block] % 8
        for k in range(8):
            h = fold == k; s, c = model(rock[~h & ~rock.bad], soil)(rock[h][["jx", "jy"]].values)
            miss.append(np.abs(rock.e.values[h] - s)); cls.append(c)
    miss, cls = np.concatenate(miss), np.concatenate(cls)
    for c, name in ((2, "fair"), (1, "rough"), (0, "blank")):
        m = miss[cls == c]; print(f"{name}: {len(m) // 5} holes, half within {np.median(m):.1f} m, 8 in 10 within {np.quantile(m, .8):.1f} m")


# --- build ------------------------------------------------------------------------------------------------------------
def build():
    import contourpy, shapely
    from PIL import Image
    from pyproj import Transformer
    from scipy.ndimage import gaussian_filter, uniform_filter
    from scipy.spatial import cKDTree
    rock, soil, logs, area, z = load(); good = rock[~rock.bad]
    ll = Transformer.from_crs(26917, 4326, always_xy=True).transform; utm = Transformer.from_crs(4326, 26917, always_xy=True).transform
    xs, ys = X0 + C / 2 + np.arange(NX) * C, Y1 - C / 2 - np.arange(NY) * C
    Q = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2); inside = shapely.contains_xy(area.buffer(60), *Q.T)
    top = np.full(NX * NY, np.nan); cls = np.zeros(NX * NY, int); top[inside], cls[inside] = model(good, soil)(Q[inside])
    top, cls, mask = top.reshape(NY, NX), cls.reshape(NY, NX), inside.reshape(NY, NX)
    def smooth(a, s):
        ok = np.isfinite(a); return np.where(ok, gaussian_filter(np.where(ok, a, 0), s) / np.maximum(gaussian_filter(ok * 1., s), 1e-9), np.nan)
    top = smooth(top, 1.6); fair, any_ = uniform_filter((cls == 2) * 1., 5) > .5, uniform_filter((cls >= 1) * 1., 5) > .5
    cls = np.where(mask & fair, 2, np.where(mask & any_, 1, 0))
    ground = np.nanmean(np.stack([z[i::5, j::5] for i in range(5) for j in range(5)]), 0)
    depth = np.maximum(smooth(ground, 1.2) - top, 0)        # for lines and bands: the ground evened out over about 100 m
    share = lambda c: 100 * (cls[mask] == c).mean(); print(f"fair {share(2):.0f}% of the city, rough {share(1):.0f}%")

    feats = []
    def chaikin(p, n=3):
        closed = np.allclose(p[0], p[-1])
        for _ in range(n):
            q = np.stack([.75 * p[:-1] + .25 * p[1:], .25 * p[:-1] + .75 * p[1:]], 1).reshape(-1, 2)
            p = np.vstack([q, q[:1]]) if closed else np.vstack([p[:1], q, p[-1:]])
        return p
    for kind, field in (("e", top), ("d", depth)):
        lo = 5 if kind == "d" else int(np.nanmin(top[cls > 0]) // 5 * 5)
        for k in (2, 1):
            g = contourpy.contour_generator(xs, ys, np.ma.array(np.nan_to_num(field), mask=(cls < k) | ~np.isfinite(field)))
            for level in range(lo, 200, 5):
                for line in g.lines(level):
                    parts = [line]
                    if k == 1:                               # only what lies outside the fair area
                        on = cls[((Y1 - line[:, 1]) // C).astype(int).clip(0, NY - 1), ((line[:, 0] - X0) // C).astype(int).clip(0, NX - 1)] == 2
                        cut = np.flatnonzero(np.diff(on.astype(int))) + 1; parts, at = [], 0
                        for piece, flag in zip(np.split(line, cut), on[np.r_[0, cut]] if len(cut) else on[:1]):
                            if not flag: parts.append(line[max(at - 1, 0):at + len(piece) + 1])
                            at += len(piece)
                    for p in parts:
                        if len(p) < 4: continue
                        s = shapely.LineString(p).simplify(4)
                        if s.length < 120: continue
                        c = shapely.LineString(chaikin(np.array(s.coords))).simplify(1)
                        feats.append({"type": "Feature", "properties": {"m": kind, "v": level, "k": k, "t": int(level % 10 == 0)},
                                      "geometry": {"type": "LineString", "coordinates": [[round(a, 5), round(b, 5)] for a, b in zip(*ll(*np.array(c.coords).T))]}})
    os.makedirs(OUT, exist_ok=True); dump = lambda o, n: json.dump(o, open(f"{OUT}/{n}", "w"), separators=(",", ":"))
    dump({"type": "FeatureCollection", "features": feats}, "contours.json"); print(len(feats), "lines")

    def cells(lng, lat):
        x, y = utm(*np.meshgrid(lng, lat)); j, i = ((x - X0) // C).astype(int), ((Y1 - y) // C).astype(int)
        return i.clip(0, NY - 1), j.clip(0, NX - 1), (i >= 0) & (i < NY) & (j >= 0) & (j < NX)
    my = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)); w = 1500; h = round(w * (my(NORTH) - my(SOUTH)) / math.radians(EAST - WEST))
    i, j, ok = cells(WEST + (np.arange(w) + .5) / w * (EAST - WEST), np.degrees(2 * np.arctan(np.exp(my(NORTH) - (np.arange(h) + .5) / h * (my(NORTH) - my(SOUTH)))) - np.pi / 2))
    c = np.where(ok, cls[i, j], 0); im = np.zeros((h, w, 4), "u1"); im[..., :3] = np.array(COLOURS)[np.digitize(np.nan_to_num(depth[i, j]), BANDS)]
    im[..., 3] = np.choose(c, [0, 95, 190]); Image.fromarray(im).save(f"{OUT}/tint.png", optimize=True)

    # What the card reads: till in the old logs, and how deep the holes that stop in soil go
    tl = logs.till.values; v = np.full((4, NX * NY), 255.); tree = cKDTree(logs[["X", "Y"]].values); at = Q[inside]; rows = []
    for l in tree.query_ball_point(at, 250):
        t = tl[l]; t = t[np.isfinite(t)]; rows.append((min(len(l), 254), 100 * len(t) / len(l) if l else 255, min(np.median(t) * 4, 254) if len(t) >= 3 else 255))
    v[:3, inside] = np.array(rows).T; sd = soil.depth.values
    v[3, inside] = [min(np.sort(sd[l])[-2] * 2, 254) if len(l) > 1 else 255 for l in cKDTree(soil[["X", "Y"]].values).query_ball_point(at, 250)]
    nx, ny = 960, 690; i, j, ok = cells(WEST + (np.arange(nx) + .5) / nx * (EAST - WEST), NORTH - (np.arange(ny) + .5) / ny * (NORTH - SOUTH))
    pack = lambda a, t: base64.b64encode(gzip.compress(a.astype(t).tobytes(), 9, mtime=0)).decode(); in_ = ok & mask[i, j]; c = cls[i, j]
    grid = {"west": WEST, "south": SOUTH, "east": EAST, "north": NORTH, "nx": nx, "ny": ny,
            "top": pack(np.where(in_ & (c > 0), np.round(np.nan_to_num(top[i, j]) * 10), 0), "<i2"), "cls": pack(np.where(in_, c, 0), "u1")}
    for name, a in zip(("logs", "till", "tilltop", "soil"), v): grid[name] = pack(np.where(in_, np.round(a.reshape(NY, NX)[i, j]), 255), "u1")
    dump(grid, "grid.json")
    dump([[round(a, 5), round(b, 5), round(float(r), 1), int(y) if y == y else 0] for a, b, r, y in zip(*ll(good.X.values, good.Y.values), good.rock, good.year)], "holes.json")
    for n in sorted(os.listdir(OUT)): print(f"{n}: {os.path.getsize(f'{OUT}/{n}') / 1e3:.0f} kB")


if __name__ == "__main__":
    todo = {"fetch": fetch, "build": build, "test": test}
    if len(sys.argv) != 2 or sys.argv[1] not in todo: sys.exit(__doc__)
    todo[sys.argv[1]]()
