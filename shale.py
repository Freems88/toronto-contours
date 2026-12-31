#!/usr/bin/env python3
"""Depth to shale in Toronto and Mississauga, from Ontario's open borehole records. Makes the map's shale layer:

  site/data/shale/contours.json   lines every 5 m: m 'd' depth below grade, m 'e' height above sea level; k 2 fair, 1 rough;
                                  and areas, m 'u', where there isn't enough to go on
  site/data/shale/tint.png        the depth bands as a picture (web mercator, bounds in grid.json)
  site/data/shale/grid.json       what the card reads: top of shale, how sure, till, how deep the holes go
  site/data/shale/holes.json      the holes that reach rock: [lng, lat, depth m, year or 0]

  python shale.py fetch           about 730 MB: both databases, the ground and the federal bedrock surface
                                  (needs mdbtools for mdb-export)
  python shale.py build           about 3 minutes
  python shale.py test            hides whole 500 m blocks of holes and predicts them from the rest
  python shale.py check           reads build/shale/reports.csv and says what looks wrong in it
  python shale.py at LAT LNG      what the map says at a point, with and without the reports

Sources (Open Government Licence - Ontario): the Ontario Borehole Database (1875-2012, mostly 1955-1971) and the
province's well records. Open Government Licence - Canada: the ground (NRCan HRDEM: 2023 lidar in Toronto, partly spring 2015 in Mississauga) and the bedrock surface of NRCan's
Southern Ontario Surficial 3D Model (2024). Needs numpy, scipy, pandas, shapely, pyproj, contourpy, pillow, rasterio
and inflate64 (environment.yml).

How it works. The top of rock in a hole is the ground when it was drilled less the depth logged; where the old ground
height is missing or more than 15 m off today's, today's is used. A hole 8 m or more off its neighbours, where those
agree among themselves, is dropped. The rest are kriged as a height above sea level, and depth is today's ground less
that. Holes that stop in soil do not push the surface down: tried, and it made the test worse, because many deep logs
leave out the rock. They do take a place out of "fair" when they outnumber the holes that found rock.

Boreholes read from sites' own geotechnical reports are optional: build/shale/reports.csv, one row a hole, columns

  site, hole, x, y, crs, ground, depth, rock, how, till, year, source

  x, y, crs    easting and northing, or lng and lat, with the EPSG number they are in (4326, 26917, 2952, ...)
  ground       surveyed ground height when drilled, m above sea level; blank if the report uses a local datum
  depth        how deep the hole went, m; rock and till: depth to the top of each, m; blank if not met
  how          "logged" or "cored" when rock was seen; "inferred" (auger refusal) is kept in the file but not used

That file stays out of this public repository, and so do its holes: the surface uses them, holes.json never lists them.
A site with 3 or more holes that reach rock counts as fair within 150 m and rough within 500 m, whatever else is near.
Tested on 233 clusters of recent wells standing in for such sites: at 60 to 150 m, 8 in 10 other holes were within 2.3 m
of the site's own level; at 350 to 500 m, 4.8 m. Fewer holes than that move the depth but colour nothing in.

Where the holes are too few, the federal surface can still say that shale is probably too deep to matter to a basement:
"over 20 m", where it puts shale over 25 m down and no hole within 300 m found rock above 20 m. It is a regional model
with triangles about 300 m across, too coarse for contours here. See test() for how often that holds."""
import base64, gzip, json, math, os, subprocess, sys, urllib.request, zipfile
import numpy as np

B, OUT = "build/shale", "site/data/shale"
URLS = {"boreholes.zip": "https://files.ontario.ca/opendata/ontario_borehole_database.zip",
        "wells.zip": "https://files.ontario.ca/moe_mapping/downloads/2Water/Well_Records/WWIS2_2026a.zip"}
TABLES = {"boreholes.zip": ["BOREHOLE_GEOCOLUMN", "BOREHOLE_GEOLOGY_STRATUM"], "wells.zip": ["tblBore_Hole", "tblFormation"]}
FEDERAL = ("https://ftp.maps.canada.ca/pub/nrcan_rncan/Topography_Topographie/Southern_Ontario_3D_Suficial_Model/"
           "Ontario_Surficial_Model.DXF.zip", 1455144310)      # the bedrock layer is the last file in it, from this byte on
DEEP, MARGIN = 20, 5                                       # metres: see the end of the notes above
DTM = "/vsicurl/https://canelevation-dem.s3.ca-central-1.amazonaws.com/hrdem-mosaic-1m/8_2-mosaic-1m-dtm.tif"
X0, Y1, NX, NY, C = 594000, 4858000, 1180, 900, 50        # the grid, UTM 17N, 50 m cells: has to hold every city below
ROCK_WORDS = ["bedrock", "shale", "limestone", "sandstone", "dolomite", "rock"]
ROCK_CODES = {str(c) for c in [*range(15, 23), 26, 36, 38, 41, 42, 45, 46, 47]}      # MAT1 in the well records
BANDS, COLOURS = [5, 10, 20, 30], [(199, 223, 240), (139, 186, 222), (77, 142, 196), (33, 94, 153), (14, 52, 99)]
WEST, SOUTH, EAST, NORTH = -79.82, 43.47, -79.08, 43.87    # the picture and the card's grid
# The cities covered: an outline each, {origin, scale, rings}. To add one: its outline in cities/, a line here, the grid and
# the picture made wide enough (city() stops if they aren't), then fetch again for the ground and the federal surface.
CITIES = {"Toronto": "site/data/search/city.json", "Mississauga": "cities/mississauga.json"}
DEEP_IN = ["Toronto"]      # where the federal surface is used: Mississauga has only 9 holes to test it on, and it was right for 65%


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
    np.save(f"{B}/federal.npy", bedrock())


def bedrock():
    """The federal model's top of bedrock at the middle of each grid cell, m above sea level (nan outside it)."""
    import re, inflate64                                     # the zip uses Deflate64, which zipfile can't read
    n = rb"\s+(-?[\d.eE+-]+)\s+"; point = lambda i: b"%d" % (10 + i) + n + b"%d" % (20 + i) + n + b"%d" % (30 + i) + n
    face = re.compile(rb"3DFACE\s+8\s+\S+\s+" + point(0) + point(1) + point(2)); url, start = FEDERAL; found, rest = [], b""
    with urllib.request.urlopen(urllib.request.Request(url, headers={"Range": f"bytes={start}-"})) as f:
        head = f.read(30)
        if f.status != 206 or head[:4] != b"PK\3\4": sys.exit("The federal model's zip has changed: find where its Bedrock file starts and update FEDERAL.")
        f.read(int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")); d = inflate64.Inflater()
        while not d.eof and (chunk := f.read(1 << 21)):
            text = rest + d.inflate(chunk); at = max(text.rfind(b"3DFACE"), 0); rest = text[at:]
            v = np.array(face.findall(text[:at]), dtype=float).reshape(-1, 3, 3)
            found.append(v[(v[..., 0].max(1) > X0) & (v[..., 0].min(1) < X0 + NX * C) & (v[..., 1].max(1) > Y1 - NY * C) & (v[..., 1].min(1) < Y1)])
    out = np.full((NY, NX), np.nan)
    for (ax, ay, az), (bx, by, bz), (cx, cy, cz) in np.concatenate(found):        # the layer is a solid: its top is the highest face
        area = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
        if abs(area) < 1e-3: continue
        j = np.arange(max(int((min(ax, bx, cx) - X0) / C), 0), min(int((max(ax, bx, cx) - X0) / C) + 1, NX))
        i = np.arange(max(int((Y1 - max(ay, by, cy)) / C), 0), min(int((Y1 - min(ay, by, cy)) / C) + 1, NY))
        x, y = np.meshgrid(X0 + C / 2 + j * C, Y1 - C / 2 - i * C)
        u, w = ((x - ax) * (cy - ay) - (cx - ax) * (y - ay)) / area, ((bx - ax) * (y - ay) - (x - ax) * (by - ay)) / area
        block = out[np.ix_(i, j)]; on = (u > -1e-6) & (w > -1e-6) & (u + w < 1 + 1e-6)
        out[np.ix_(i, j)] = np.where(on, np.fmax(block, az + u * (bz - az) + w * (cz - az)), block)
    return out


def deep(rock, Q, now):
    """How far down the federal surface puts shale at each point, where that reads as "over 20 m"; nan elsewhere."""
    from scipy.ndimage import map_coordinates
    from scipy.spatial import cKDTree
    t = map_coordinates(np.load(f"{B}/federal.npy"), [(Y1 - Q[:, 1]) / C - .5, (Q[:, 0] - X0) / C - .5], order=1, mode="nearest")
    d = now - t; high = rock[rock.now - rock.e < DEEP]
    return np.where((d > DEEP + MARGIN) & (cKDTree(high[["X", "Y"]].values).query(Q)[0] > 300), d, np.nan)


# --- the holes --------------------------------------------------------------------------------------------------------
def cities():
    """Each city's outline, UTM 17N."""
    import shapely
    from pyproj import Transformer
    to = Transformer.from_crs(4326, 26917, always_xy=True).transform; found = {}
    for name, path in CITIES.items():
        c = json.load(open(path)); (ox, oy), k = c["origin"], c["scale"]; rings = [np.array(r) / k + [ox, oy] for r in c["rings"]]
        w, s, e, n = *np.min([r.min(0) for r in rings], 0), *np.max([r.max(0) for r in rings], 0)
        if w < WEST or s < SOUTH or e > EAST or n > NORTH: sys.exit(f"{name} runs past WEST, SOUTH, EAST, NORTH: make them wider")
        out = shapely.Polygon()
        for r in rings: out = out.symmetric_difference(shapely.Polygon(np.c_[to(*r.T)]).buffer(0))
        x0, y0, x1, y1 = out.bounds
        if x0 < X0 or x1 > X0 + NX * C or y0 < Y1 - NY * C or y1 > Y1: sys.exit(f"{name} runs past the grid: change X0, Y1, NX, NY")
        found[name] = out
    return found


def city():
    """Everything the map covers, as one shape. The outlines come from different sources, so slivers between them are closed."""
    import shapely
    return shapely.union_all(list(cities().values())).buffer(40).buffer(-40)


def named(X, Y):
    """The city each point is in ("" outside them all)."""
    import shapely
    out = np.full(len(X), "", dtype=object)
    for name, shape in cities().items(): out[(out == "") & shapely.contains_xy(shape.buffer(60), X, Y)] = name
    return out


def tops(layers, hole, top, bottom):
    """Top of the rock a hole ends in (nan if it ends in soil), and its deepest layer."""
    s = layers.sort_values([hole, top, bottom], kind="stable"); s = s.assign(soil=~s.rock)
    after = s.iloc[::-1].groupby(hole, sort=False).soil.cumsum().iloc[::-1]     # soil layers from here down
    return s[after == 0].groupby(hole)[top].min().rename("rock"), s.groupby(hole)[bottom].max().rename("maxd")


COLUMNS = ["site", "hole", "x", "y", "crs", "ground", "depth", "rock", "how", "till", "year", "source"]


def reports():
    """The holes read from sites' own reports, or None when there is no file."""
    import pandas as pd
    from pyproj import Transformer
    path = f"{B}/reports.csv"
    if not os.path.exists(path): return None
    r = pd.read_csv(path, dtype={"site": str, "hole": str, "how": str, "source": str}, skipinitialspace=True)
    lost = [c for c in COLUMNS if c not in r]
    if lost: sys.exit(f"{path} has no column: {', '.join(lost)}")
    num = ["x", "y", "crs", "ground", "depth", "rock", "till", "year"]; r[num] = r[num].apply(pd.to_numeric, errors="raise")
    if r[["site", "hole", "x", "y", "crs", "depth"]].isna().any().any(): sys.exit(f"{path}: every hole needs a site, hole, x, y, crs and depth")
    r["how"] = r.how.fillna("").str.strip().str.lower()
    odd = r[r.rock.notna() & ~r.how.isin(["logged", "cored", "inferred"])]
    if len(odd): sys.exit(f"{path}: say how rock was found (logged, cored or inferred) at " + ", ".join(odd.site + " " + odd.hole))
    r["X"], r["Y"] = np.nan, np.nan
    for c, g in r.groupby("crs"):
        r.loc[g.index, "X"], r.loc[g.index, "Y"] = Transformer.from_crs(int(c), 26917, always_xy=True).transform(g.x.values, g.y.values)
    return r


def load(use_reports=True):
    import pandas as pd, shapely
    area = city(); z = np.load(f"{B}/ground10.npy")
    if z.shape != (NY * 5, NX * 5): sys.exit("The ground in build/shale is for another area: run fetch again")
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
    b = b.assign(x=b.X.round(), y=b.Y.round(), src=0, site="", was=b.ORIG_ELEV).drop_duplicates(["x", "y", "depth"])
    w = read("tblBore_Hole", usecols=["BORE_HOLE_ID", "DATE_COMPLETED", "ZONE", "EAST83", "NORTH83", "UTMRC"])
    w = clip(w[(w.ZONE == 17) & w.UTMRC.isin([1, 2, 3, 4])], "EAST83", "NORTH83").set_index("BORE_HOLE_ID")     # placed within 100 m
    f = pd.concat(c[c.BORE_HOLE_ID.isin(w.index)] for c in read("tblFormation", chunksize=500000))
    k = f.FORMATION_END_DEPTH_UOM.map({"ft": .3048, "inch": .0254}).fillna(1)
    f = f.assign(t=f.FORMATION_TOP_DEPTH * k, e=f.FORMATION_END_DEPTH * k).dropna(subset=["t"])
    f["rock"] = f.MAT1.astype(str).str.replace(".0", "", regex=False).isin(ROCK_CODES)
    for t in tops(f, "BORE_HOLE_ID", "t", "e"): w[t.name] = t
    y = pd.to_datetime(w.DATE_COMPLETED, format="%m/%d/%y %H:%M:%S", errors="coerce").dt.year
    w = w[w.maxd.notna()].assign(depth=lambda d: d.maxd, year=y.where(y <= 2026, y - 100), src=1, site="", was=np.nan, till=np.nan)
    cols = ["X", "Y", "rock", "depth", "till", "year", "src", "site", "was"]
    r = reports() if use_reports else None
    if r is not None: r = r[r.how != "inferred"].assign(src=2, was=r.ground)
    d = pd.concat([b[cols], w[cols]] + ([] if r is None else [r[cols]]), ignore_index=True)
    d["now"] = z[((Y1 - d.Y) / 10).astype(int), ((d.X - X0) / 10).astype(int)]; d = d[d.now.notna()]
    d["then"] = np.where((d.was > 70) & ((d.was - d.now).abs() < 15), d.was, d.now)
    j = np.random.default_rng(0).normal(0, .5, (len(d), 2)); d["jx"], d["jy"] = d.X + j[:, 0], d.Y + j[:, 1]     # no two in one spot
    rock = d[(d.rock > 0) & (d.rock < 150)].assign(e=lambda q: q.then - q.rock)
    soil = d[d.rock.isna() & (d.depth > 3) & (d.depth < 120)].assign(bottom=lambda q: q.then - q.depth)
    from scipy.spatial import cKDTree
    P = rock[["jx", "jy"]].values; dist, i = cKDTree(P).query(P, k=9)
    near = rock.e.values[i[:, 1:]]; med = np.median(near, 1); mad = np.median(np.abs(near - med[:, None]), 1)
    rock["bad"] = (np.abs(rock.e - med) > np.maximum(8, 5 * mad)) & (dist[:, 8] < 600) & (rock.src != 2)
    for _, h in rock[rock.src == 2].groupby("site"):        # a site's own report outranks an open record that is far off it
        if len(h) >= 3: rock["bad"] |= (rock.src != 2) & (np.hypot(rock.X - h.X.mean(), rock.Y - h.Y.mean()) < 500) & ((rock.e - h.e.median()).abs() > 10)
    print(f"{len(rock)} holes reach rock, {rock.bad.sum()} dropped; {len(soil)} stop in soil")
    return rock, soil, d[(d.src != 1) & (d.depth >= 6)], area, z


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
    Pall, vall = rock[["jx", "jy"]].values, rock.e.values
    own = rock.src == 2; size = rock[own].groupby("site").size(); own = own & rock.site.isin(size[size >= 3].index)
    sites = cKDTree(Pall[own]) if own.any() else None        # sites with their own report: see the top of this file
    rock = rock[rock.src != 2]                              # how sure the rest is, from the open records alone
    P, v, S = rock[["jx", "jy"]].values, rock.e.values, soil[["jx", "jy"]].values
    miss = np.abs(v - krige(P, v, P, skip=100)); T = cKDTree(P)
    past = cKDTree(S[soil.bottom.values < krige(P, v, S) - 5])           # soil holes well past where rock should be
    def f(Q):
        dist, i = T.query(Q, k=25); near = dist[:, 0]; ok = dist < 1500
        local = np.array([np.quantile(miss[a[m]], .8) if m.sum() >= 8 else 99 for a, m in zip(i, ok)])
        err = np.maximum(np.interp(near, [50, 150, 275, 425, 750, 2000], [2.2, 2.9, 3.8, 8.2, 14, 30]), local)
        n = (dist <= 500).sum(1); count = lambda t: np.array([len(q) for q in t.query_ball_point(Q, 150)])
        doubt = count(past); fair = (near <= 350) & (n >= 4) & (err <= 5) & ~((doubt >= 2) & (doubt > count(T)))
        c = np.where(fair, 2, np.where((near <= 500) & (n >= 2) & (err <= 10), 1, 0))
        if sites: away = sites.query(Q)[0]; c = np.maximum(c, np.where(away <= 150, 2, np.where(away <= 500, 1, 0)))
        return krige(Pall, vall, Q), c
    return f


def test():
    import pandas as pd
    rock, soil, *_ = load()
    block = pd.factorize((rock.X // 500).astype(int) * 100003 + (rock.Y // 500).astype(int))[0]; miss, cls, far, over = [], [], [], []; where = named(rock.X.values, rock.Y.values); at = []
    for seed in range(1, 6):                                 # five different splits: one alone moves "rough" by a metre or so
        fold = np.random.default_rng(seed).permutation(block.max() + 1)[block] % 8
        for k in range(8):
            h = fold == k; s, c = model(rock[~h & ~rock.bad], soil)(rock[h][["jx", "jy"]].values)
            miss.append(np.abs(rock.e.values[h] - s)); cls.append(c); at.append(where[h]); now = rock.now.values[h]
            says = (c == 0) & np.isfinite(deep(rock[~h & ~rock.bad], rock[h][["X", "Y"]].values, now)) & ~rock.bad.values[h]; far.append((now - rock.e.values[h])[says]); over.append(where[h][says])
    far, over, miss, cls, at = map(np.concatenate, (far, over, miss, cls, at))
    for place in CITIES:
        print(place)
        for c, name in ((2, "fair"), (1, "rough"), (0, "blank")):
            m = miss[(cls == c) & (at == place)]
            if len(m): print(f"  {name}: {len(m) // 5} holes, half within {np.median(m):.1f} m, 8 in 10 within {np.quantile(m, .8):.1f} m")
        m = far[over == place]
        if len(m): print(f"  over {DEEP} m: {len(m) // 5} holes, {100 * (m > DEEP).mean():.0f}% were, {100 * (m > DEEP - 3).mean():.0f}% over {DEEP - 3} m")


# --- build ------------------------------------------------------------------------------------------------------------
def build():
    import contourpy, shapely
    from PIL import Image
    from pyproj import Transformer
    from scipy.ndimage import gaussian_filter, uniform_filter
    from scipy.spatial import cKDTree
    r = reports(); used = 0 if r is None else r.site.nunique()
    if os.path.exists(f"{OUT}/grid.json"):
        had = json.load(open(f"{OUT}/grid.json")).get("reports", 0)
        if used < had: sys.exit(f"The map was built with {had} site reports and {B}/reports.csv has {used}. Get the full file first.")
    rock, soil, logs, area, z = load(); good = rock[~rock.bad]
    ll = Transformer.from_crs(26917, 4326, always_xy=True).transform; utm = Transformer.from_crs(4326, 26917, always_xy=True).transform
    xs, ys = X0 + C / 2 + np.arange(NX) * C, Y1 - C / 2 - np.arange(NY) * C
    Q = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2); inside = shapely.contains_xy(area.buffer(60), *Q.T)
    top = np.full(NX * NY, np.nan); cls = np.zeros(NX * NY, int); top[inside], cls[inside] = model(good, soil)(Q[inside])
    top, cls, mask = top.reshape(NY, NX), cls.reshape(NY, NX), inside.reshape(NY, NX)
    def smooth(a, s):
        ok = np.isfinite(a); return np.where(ok, gaussian_filter(np.where(ok, a, 0), s) / np.maximum(gaussian_filter(ok * 1., s), 1e-9), np.nan)
    raw, top = top, smooth(top, 1.6); own = good[good.src == 2]
    if len(own):                                             # don't smooth a site's own holes away: full weight to 100 m, none past 300 m
        w = np.clip(1.5 - cKDTree(own[["X", "Y"]].values).query(Q)[0].reshape(NY, NX) / 200, 0, 1); top = np.where(w > 0, w * raw + (1 - w) * top, top)
    fair, any_ = uniform_filter((cls == 2) * 1., 5) > .5, uniform_filter((cls >= 1) * 1., 5) > .5
    cls = np.where(mask & fair, 2, np.where(mask & any_, 1, 0))
    ground = np.nanmean(np.stack([z[i::5, j::5] for i in range(5) for j in range(5)]), 0)
    depth = np.maximum(smooth(ground, 1.2) - top, 0)        # for lines and bands: the ground evened out over about 100 m
    far = np.full((NY, NX), np.nan); far[inside.reshape(NY, NX)] = deep(good, Q[inside], ground.reshape(-1)[inside])
    where = named(*Q.T).reshape(NY, NX)
    far = np.where(mask & np.isin(where, DEEP_IN) & (cls == 0) & (uniform_filter(np.isfinite(far) * 1., 5) > .5), smooth(far, 1.6), np.nan)      # only where the map is blank
    for name in CITIES:
        m = mask & (where == name); print(f"{name}: fair {100 * (cls[m] == 2).mean():.0f}%, rough {100 * (cls[m] == 1).mean():.0f}%, over {DEEP} m {100 * np.isfinite(far[m]).mean():.0f}%")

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
    # Where the map can say nothing, as areas for the page to hatch; "over 20 m" gets no colour, only words on the map
    for ring, at in zip(*contourpy.contour_generator(xs, ys, (mask & (cls == 0) & ~np.isfinite(far)) * 1., fill_type="OuterOffset").filled(.5, 2)):
        rings = [ring[a:b] for a, b in zip(at[:-1], at[1:])]; area = shapely.Polygon(rings[0], rings[1:]).buffer(0).simplify(12)
        for a in getattr(area, "geoms", [area]):
            if a.area > 40000: feats.append({"type": "Feature", "properties": {"m": "u"}, "geometry": {"type": "Polygon", "coordinates":
                [[[round(x, 5), round(y, 5)] for x, y in zip(*ll(*np.array(q.coords).T))] for q in (a.exterior, *a.interiors)]}})
    os.makedirs(OUT, exist_ok=True); dump = lambda o, n: json.dump(o, open(f"{OUT}/{n}", "w"), separators=(",", ":"))
    dump({"type": "FeatureCollection", "features": feats}, "contours.json"); print(len(feats), "lines and areas")

    def cells(lng, lat):
        x, y = utm(*np.meshgrid(lng, lat)); j, i = ((x - X0) // C).astype(int), ((Y1 - y) // C).astype(int)
        return i.clip(0, NY - 1), j.clip(0, NX - 1), (i >= 0) & (i < NY) & (j >= 0) & (j < NX)
    my = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)); w = round(1500 / .58 * (EAST - WEST)); h = round(w * (my(NORTH) - my(SOUTH)) / math.radians(EAST - WEST))
    i, j, ok = cells(WEST + (np.arange(w) + .5) / w * (EAST - WEST), np.degrees(2 * np.arctan(np.exp(my(NORTH) - (np.arange(h) + .5) / h * (my(NORTH) - my(SOUTH)))) - np.pi / 2))
    c = np.where(ok, cls[i, j], 0); im = np.zeros((h, w, 4), "u1"); im[..., :3] = np.array(COLOURS)[np.digitize(np.nan_to_num(depth[i, j]), BANDS)]
    im[..., 3] = np.choose(c, [0, 95, 190]); Image.fromarray(im).save(f"{OUT}/tint.png", optimize=True)

    # What the card reads: till in the old logs, and how deep the holes that stop in soil go
    tl = logs.till.values; v = np.full((4, NX * NY), 255.); tree = cKDTree(logs[["X", "Y"]].values); at = Q[inside]; rows = []
    for l in tree.query_ball_point(at, 250):
        t = tl[l]; t = t[np.isfinite(t)]; rows.append((min(len(l), 254), 100 * len(t) / len(l) if l else 255, min(np.median(t) * 4, 254) if len(t) >= 3 else 255))
    v[:3, inside] = np.array(rows).T; sd = soil.depth.values
    v[3, inside] = [min(np.sort(sd[l])[-2] * 2, 254) if len(l) > 1 else 255 for l in cKDTree(soil[["X", "Y"]].values).query_ball_point(at, 250)]
    nx, ny = round(960 / .58 * (EAST - WEST)), round(690 / .31 * (NORTH - SOUTH)); i, j, ok = cells(WEST + (np.arange(nx) + .5) / nx * (EAST - WEST), NORTH - (np.arange(ny) + .5) / ny * (NORTH - SOUTH))
    pack = lambda a, t: base64.b64encode(gzip.compress(a.astype(t).tobytes(), 9, mtime=0)).decode(); in_ = ok & mask[i, j]; c = cls[i, j]
    grid = {"west": WEST, "south": SOUTH, "east": EAST, "north": NORTH, "nx": nx, "ny": ny, "reports": used,
            "top": pack(np.where(in_ & (c > 0), np.round(np.nan_to_num(top[i, j]) * 10), 0), "<i2"), "cls": pack(np.where(in_, c, 255), "u1")}     # 255: outside the cities
    grid["depth"] = pack(np.where(in_ & (c > 0), np.round(np.nan_to_num(ground - top)[i, j] * 2).clip(0, 254), 255), "u1")     # half metres
    grid["deep"] = pack(np.where(in_, np.round(np.nan_to_num(far[i, j])).clip(0, 254), 0), "u1")     # the federal depth; 0 where the map doesn't use it
    for name, a in zip(("logs", "till", "tilltop", "soil"), v): grid[name] = pack(np.where(in_, np.round(a.reshape(NY, NX)[i, j]), 255), "u1")
    dump(grid, "grid.json"); public = good[good.src != 2]     # never a hole from a site's own report
    dump([[round(a, 5), round(b, 5), round(float(r), 1), int(y) if y == y else 0] for a, b, r, y in zip(*ll(public.X.values, public.Y.values), public.rock, public.year)], "holes.json")
    for n in sorted(os.listdir(OUT)): print(f"{n}: {os.path.getsize(f'{OUT}/{n}') / 1e3:.0f} kB")


# --- reports ----------------------------------------------------------------------------------------------------------
def check():
    r = reports()
    if r is None: sys.exit(f"no {B}/reports.csv")
    import shapely
    rock, soil, _, area, z = load(False); f = model(rock[~rock.bad], soil); bad = 0
    top, cls = f(r[["X", "Y"]].values)
    for (_, h), t, c in zip(r.iterrows(), top, cls):
        say = []
        if not shapely.contains_xy(area, h.X, h.Y): say.append("outside Toronto: wrong place or crs?")
        else:
            now = z[int((Y1 - h.Y) / 10), int((h.X - X0) / 10)]; mates = r[(r.site == h.site) & (r.hole != h.hole)]
            if abs(h.ground - now) > 3: say.append(f"ground {h.ground:.1f} in the report, {now:.1f} today: regraded, a local datum or the wrong place?")
            if len(mates) and np.hypot(mates.X - h.X, mates.Y - h.Y).min() > 250: say.append("over 250 m from the site's other holes")
            if h.rock > 0:
                e = (h.ground if h.ground > 70 else now) - h.rock; peers = mates[mates.rock > 0]
                old = f"map now says {now - t:.1f} ({('blank', 'rough', 'fair')[c]})"
                off = len(peers) and abs(h.rock - peers.rock.median()) > 5
                print(f"{h.site} {h.hole}: rock at {h.rock:.1f} m, {e:.1f} m above sea level; {old}" + ("  << over 5 m off the site's other holes" if off else "")); bad += bool(off)
        if h.rock > h.depth or h.till > h.depth: say.append("rock or till is deeper than the hole")
        for s in say: bad += 1; print(f"{h.site} {h.hole}  << {s}")
    dup = r[r.duplicated(["site", "hole"])]
    for _, h in dup.iterrows(): bad += 1; print(f"{h.site} {h.hole}  << listed twice")
    n = r[(r.rock > 0) & (r.how != "inferred")].groupby("site").size()
    for s in r.site.unique(): print(f"{s}: {(r.site == s).sum()} holes, {n.get(s, 0)} reach rock" + ("" if n.get(s, 0) >= 3 else ": too few to colour anything in"))
    print(f"{bad} things to look at" if bad else "nothing looks wrong")


def at(lat, lng):
    from pyproj import Transformer
    q = np.array([Transformer.from_crs(4326, 26917, always_xy=True).transform(lng, lat)])
    for name, use in (("open records", False), ("with reports", True)):
        if use and reports() is None: continue
        rock, soil, _, _, z = load(use); good = rock[~rock.bad]; (top,), (c,) = model(good, soil)(q)
        now = z[int((Y1 - q[0, 1]) / 10), int((q[0, 0] - X0) / 10)]; d = np.sort(np.hypot(*(good[["X", "Y"]].values - q).T))
        print(f"{name}: {('blank on the map', 'rough', 'fair')[c]}, about {now - top:.0f} m to rock; nearest holes that reach it {d[0]:.0f}, {d[1]:.0f}, {d[2]:.0f} m away")


if __name__ == "__main__":
    todo = {"fetch": fetch, "build": build, "test": test, "check": check}
    if len(sys.argv) == 4 and sys.argv[1] == "at": at(float(sys.argv[2]), float(sys.argv[3])); sys.exit()
    if len(sys.argv) != 2 or sys.argv[1] not in todo: sys.exit(__doc__)
    todo[sys.argv[1]]()
