#!/usr/bin/env python3
"""Likely buried creeks in Toronto and Mississauga. Our reading of open data, not a historical record.

  site/data/likely_creeks.geojson

  python creeks.py build                 both cities (--areas cooksville,west for a quick test)
  python creeks.py check                 how often the pipe rule lands on a creek the Lost Rivers map already shows

The same steps in both cities:

  mapped   drawn. A stream on the federal/provincial map of 1982 (1992 in places) (NRCan National Hydro Network) with no open water
           in the City's current mapping within 25 m and no channel left in the lidar, for at least 150 m. Left out where
           the Lost Rivers map already shows the creek, or where the sewer beside it is older than the map.
  pipe     never drawn. A storm or combined sewer 0.9 m or wider that runs for 300 m or more along a valley bottom in the
           lidar, within 100 m of a Lost Rivers creek, so a tap on that creek can say when the sewer went in.

Pipes alone are not drawn as creeks: in a part of Toronto the settings were not tuned on, about a third of what the pipe
rule finds is more than 60 m from any known creek (python creeks.py check). Install dates are the City's: a clue to when
a creek was buried, not proof, since a pipe can be a replacement."""
import argparse, itertools, json, urllib.request, warnings, zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
B = ROOT / "build" / "creeks"
OUT = ROOT / "site" / "data" / "likely_creeks.geojson"
CKAN = "https://ckan0.cf.opendata.inter.prod-toronto.ca/dataset/"
FILES = {
    "sewers.gpkg": CKAN + "71a2da32-2a26-4343-bcaf-8ca63a696060/resource/bf42b6f4-a8af-4ce9-8e42-bd66dbac608f/download/sewer-gravity-main-2952.gpkg",
    "waterline.gpkg": CKAN + "0ffda5f7-bd56-464c-803e-5c844f24c870/resource/945b7067-dbbe-4854-8059-53ab0288f6e6/download/water-line-2952.gpkg",
    "waterbody.gpkg": CKAN + "f352a9e9-4077-4c59-b0a9-f35a56fb24be/resource/ac60eaeb-0817-4dbc-8941-5192638fae7f/download/water-body-2952.gpkg",
    "nhn_02hb.zip": "https://ftp.maps.canada.ca/pub/nrcan_rncan/vector/geobase_nhn_rhn/gdb_en/02/nhn_rhn_02hb000_gdb_en.zip",
    "nhn_02hc.zip": "https://ftp.maps.canada.ca/pub/nrcan_rncan/vector/geobase_nhn_rhn/gdb_en/02/nhn_rhn_02hc000_gdb_en.zip",
}
MISS = "https://services6.arcgis.com/hM5ymMLbxIyWTjn2/arcgis/rest/services/"
CRS = 2952
# city, lon/lat window (None = the whole city). "check" is an area the settings were not tuned on.
AREAS = {"toronto": ("tor", None), "mississauga": ("miss", None),
         "cooksville": ("miss", (-79.690, 43.545, -79.555, 43.655)), "west": ("tor", (-79.500, 43.625, -79.360, 43.735)),
         "check": ("tor", (-79.360, 43.665, -79.220, 43.775))}
RES = 4                                             # metres: the lidar's own 4 m overview is enough
HA, DEEP, WIDE, NEAR, ANGLE, RUN, GAP = 25, 1.0, 900, 40, 35, 300, 250
GONE_FROM, NO_CHANNEL, GONE_RUN, SIDE_PIPE = 25, .5, 150, 600


# --- Data -------------------------------------------------------------------
def arcgis(layer, dst):
    """Every feature of a Mississauga layer, 2,000 at a time, checked against the server's own count."""
    import geopandas as gpd, requests
    from concurrent.futures import ThreadPoolExecutor
    u = f"{MISS}{layer}/FeatureServer/0/query"
    n = requests.get(u, params=dict(where="1=1", returnCountOnly="true", f="json"), timeout=60).json()["count"]
    def page(o):
        r = requests.get(u, params=dict(where="1=1", outFields="*", outSR=CRS, orderByFields="FID", resultOffset=o, resultRecordCount=1000, f="geojson"), timeout=90)
        r.raise_for_status(); return r.json()["features"]
    with ThreadPoolExecutor(6) as ex: fs = sum(ex.map(page, range(0, n, 1000)), [])
    if len(fs) != n: raise SystemExit(f"{layer}: got {len(fs)} of {n}")
    gpd.GeoDataFrame.from_features([f for f in fs if f["geometry"]], crs=CRS).to_file(dst)


def fetch():
    import geopandas as gpd, pandas as pd
    B.mkdir(parents=True, exist_ok=True)
    for name, url in FILES.items():
        if not (B / name).exists(): print("downloading", name); urllib.request.urlretrieve(url, B / name)
    for layer in ("StormSegment", "Waterbody", "Culvert_Ditch"):
        if not (B / f"{layer}.gpkg").exists(): print("downloading", layer); arcgis(layer, B / f"{layer}.gpkg")
    if not (B / "nhn.gpkg").exists():
        parts = []
        for z in ("nhn_02hb", "nhn_02hc"):
            with zipfile.ZipFile(B / f"{z}.zip") as f: f.extractall(B / z)
            parts.append(gpd.read_file(next((B / z).rglob("*.gdb")), layer="NHN_HN_NLFLOW_1").to_crs(CRS))
        h = pd.concat(parts); h = h[h.networkFlowType == 1].cx[270000:350000, 4810000:4865000]      # 1 = a stream someone saw
        h[["validityDate", "name1", "geometry"]].to_file(B / "nhn.gpkg")


def dem(name):
    import rasterio
    from pyproj import Transformer
    from rasterio.enums import Resampling
    from rasterio.vrt import WarpedVRT
    from contours import HRDEM_DTM
    f = B / f"dem_{name}.tif"
    if not f.exists():
        if AREAS[name][1]:
            w, s, e, n = AREAS[name][1]; t = Transformer.from_crs(4326, CRS, always_xy=True)
            xs, ys = zip(*[t.transform(x, y) for x in (w, e) for y in (s, n)])
        else:                                        # 1 km past the city line, so valleys near it keep their catchment
            w, s, e, n = cities()[AREAS[name][0]].bounds; xs, ys = (w - 1000, e + 1000), (s - 1000, n + 1000)
        x0, x1, y0, y1 = (round(v / RES) * RES for v in (min(xs), max(xs), min(ys), max(ys)))
        with rasterio.open(HRDEM_DTM, overview_level=1) as src, WarpedVRT(
                src, crs=f"EPSG:{CRS}", transform=rasterio.transform.from_origin(x0, y1, RES, RES),
                width=(x1 - x0) // RES, height=(y1 - y0) // RES, resampling=Resampling.bilinear) as v:
            p = dict(driver="GTiff", width=v.width, height=v.height, count=1, dtype="float32", crs=v.crs, transform=v.transform, compress="deflate")
            with rasterio.open(f, "w", **p) as d: d.write(v.read(1), 1)
    r = rasterio.open(f); z = r.read(1)
    return r, np.where(z < -1000, 74.9, z)


def cities():
    """The two cities' outlines, from the boundary files contours.py uses."""
    import geopandas as gpd
    from contours import MISSISSAUGA_BOUNDARY, TORONTO_BOUNDARY_ZIP
    for f, u in (("toronto.zip", TORONTO_BOUNDARY_ZIP), ("miss.geojson", MISSISSAUGA_BOUNDARY)):
        if not (B / f).exists(): urllib.request.urlretrieve(u, B / f)
    return {"tor": gpd.read_file(f"zip://{B / 'toronto.zip'}").to_crs(CRS).union_all(), "miss": gpd.read_file(B / "miss.geojson").to_crs(CRS).union_all()}


def pipes(city, bounds):
    """Storm and combined sewers: d = width in mm, yr = install year."""
    import geopandas as gpd, pandas as pd
    if city == "tor":
        s = gpd.read_file(B / "sewers.gpkg", bbox=tuple(bounds)); s = s[s["Sewer Gravity Flow Type"].isin(["Storm", "Combined", "CSO", "SCSO"])]
        d, yr = pd.to_numeric(s["Sewer Gravity Diameter"], errors="coerce"), pd.to_datetime(s["Sewer Gravity Install Date"], errors="coerce").dt.year
    else:
        s = gpd.read_file(B / "StormSegment.gpkg", bbox=tuple(bounds)); d = s[["DIAMETER", "SPAN"]].max(axis=1)
        yr = pd.to_datetime(s.INSTALLDAT, errors="coerce", unit="ms" if s.INSTALLDAT.dtype.kind in "if" else None).dt.year
    s = gpd.GeoDataFrame({"d": d, "yr": yr.where(yr > 1800), "geometry": s.geometry}, crs=CRS)
    s = s[(s.d >= SIDE_PIPE) & s.geometry.notna()].explode(index_parts=False); return s[s.length > 1].reset_index(drop=True)


def open_water(bounds):
    """Open water in either city's mapping: creeks on the city line can be in only one of them."""
    import geopandas as gpd
    read = lambda f: gpd.read_file(B / f"{f}.gpkg", bbox=tuple(bounds)); c = read("Culvert_Ditch")
    return [g for d in (read("waterbody"), read("waterline"), read("Waterbody"), c[c.FEATURE == "DITCH"]) for g in d.geometry]


def lost_rivers():
    import geopandas as gpd
    g = gpd.read_file(ROOT / "site" / "data" / "lost_rivers.geojson").to_crs(CRS); return g[g.kind != "shore1882"]


# --- Geometry helpers -------------------------------------------------------
def points(lines, step=10):
    """Points every `step` metres along each line: the points, the line's bearing there, and which line."""
    import shapely
    P, T, I = [], [], []
    for i, l in enumerate(lines):
        L = l.length; k = max(1, round(L / step)); d = (np.arange(k) + .5) * L / k
        a, b = (shapely.line_interpolate_point(l, np.clip(d + o, 0, L)) for o in (-10, 10))
        P.append(shapely.line_interpolate_point(l, d)); T.append(np.arctan2(shapely.get_y(b) - shapely.get_y(a), shapely.get_x(b) - shapely.get_x(a))); I.append(np.full(k, i))
    return (np.concatenate(P), np.concatenate(T), np.concatenate(I)) if P else (np.array([], object), np.array([]), np.array([], int))


def near(P, geoms, dist):
    from shapely import STRtree
    m = np.zeros(len(P), bool); m[STRtree(list(geoms)).query(P, predicate="dwithin", distance=dist)[0]] = True; return m


def alongside(P, T, Q, TQ):
    """Pairs (i, j) where Q[j] is within NEAR of P[i] and the two lines run the same way."""
    from shapely import STRtree
    i, j = STRtree(list(Q)).query(P, predicate="dwithin", distance=NEAR); ok = np.abs(np.sin(T[i] - TQ[j])) < np.sin(np.radians(ANGLE)); return i[ok], j[ok]


def at(r, a, P):
    import shapely
    c, w = (shapely.get_x(P) - r.bounds.left) // RES, (r.bounds.top - shapely.get_y(P)) // RES
    return a[w.astype(int).clip(0, a.shape[0] - 1), c.astype(int).clip(0, a.shape[1] - 1)]


def years(s):
    """The years most of a set of pipes went in, by length: (from, to), or (0, 0)."""
    s = s[s.yr.notna()].sort_values("yr")
    if not len(s): return 0, 0
    c = s.L.cumsum() / s.L.sum(); return int(s.yr[c >= .1].iloc[0]), int(s.yr[c >= .9].iloc[0])


# --- The two rules ----------------------------------------------------------
def valley_pipes(r, z, s, wet):
    """Wide sewers that follow a valley bottom, away from the water in `wet`."""
    import geopandas as gpd, networkx as nx, pyflwdir
    from scipy.ndimage import gaussian_filter, uniform_filter
    zs = gaussian_filter(z, 20 / RES)
    fl = pyflwdir.from_dem(np.maximum(zs, 75.4).astype("f4"), nodata=-9999, transform=r.transform, latlon=False, outlets="edge")
    v = gpd.GeoDataFrame.from_features(fl.streams(mask=fl.upstream_area("cell") * RES ** 2 / 1e4 >= HA, min_sto=1), crs=CRS)
    P, T, _ = points(v.explode(index_parts=False).geometry)
    k = at(r, uniform_filter(zs, 400 // RES | 1) - zs, P) >= DEEP; P, T = P[k], T[k]     # below the average ground within 200 m
    s = s[s.d >= WIDE].reset_index(drop=True); Q, TQ, I = points(s.geometry)
    hit = np.zeros(len(Q), bool); hit[alongside(Q, TQ, P, T)[0]] = True; w = near(Q, wet, 30); n = np.bincount(I)
    good, soggy = np.bincount(I, hit & ~w) / n >= .5, np.bincount(I, w) / n >= .5
    # Join pipes end to end, step over short gaps, and keep the long runs.
    key = lambda c: (round(c[0] * 2) / 2, round(c[1] * 2) / 2); G = nx.Graph()
    for i, g in enumerate(s.geometry): G.add_edge(key(g.coords[0]), key(g.coords[-1]), i=i, L=g.length)
    E = list(G.edges(data=True)); keep = set(np.flatnonzero(good)); ends = {n for a, b, d in E if good[d["i"]] for n in (a, b)}
    rest = nx.Graph([e for e in E if not good[e[2]["i"]] and not soggy[e[2]["i"]]])
    for a in ends & set(rest):
        dist, path = nx.single_source_dijkstra(rest, a, cutoff=GAP, weight="L")
        for b in dist:
            if b != a and b in ends: keep |= {rest.edges[e]["i"] for e in zip(path[b], path[b][1:])}
    H = nx.Graph([e for e in E if e[2]["i"] in keep]); s["run"] = -1
    for c, nodes in enumerate(nx.connected_components(H)):
        i = [d["i"] for *_, d in H.subgraph(nodes).edges(data=True)]
        if s.length[i].sum() >= RUN: s.loc[i, "run"] = c
    return s[s.run >= 0].copy()


def gone_streams(r, z, h, s, water):
    """Stretches of 1982 stream with nothing left at the surface, and the pipe beside each."""
    from scipy.ndimage import gaussian_filter, uniform_filter
    from shapely.ops import substring
    chan = uniform_filter(z, 60 // RES) - gaussian_filter(z, .6); s = s.assign(L=s.length); Q, TQ, IQ = points(s.geometry); out = []
    P, T, I = points(h.geometry); gone = ~near(P, water, GONE_FROM) & (at(r, chan, P) < NO_CHANNEL); a, b = alongside(P, T, Q, TQ)
    for i in range(len(h)):
        k = np.flatnonzero(I == i); g = h.geometry.iloc[i]; st = g.length / len(k)
        m = uniform_filter(gone[k].astype(float), 11, mode="nearest") > .5; e = np.flatnonzero(np.diff(np.r_[0, m, 0]))
        for u, v in zip(e[::2], e[1::2]):
            if (v - u) * st < min(GONE_RUN, .9 * g.length) or (v - u) * st < 60: continue
            q = np.isin(a, k[u:v]); p = s.iloc[np.unique(IQ[b[q]])]; share = len(np.unique(a[q])) / (v - u); y = years(p) if share >= .4 else (0, 0)
            out.append(dict(kind="mapped", name=h.name1.iloc[i] or "", map=int(str(h.validityDate.iloc[i])[:4] or 0), y0=y[0], y1=y[1], mm=int(p.d.max()) if y[0] else 0, geometry=substring(g, u * st, v * st)))
    return out


def join(rows):
    """Drop pieces that, with what they touch, add up to less than GONE_RUN."""
    import geopandas as gpd, networkx as nx
    if not rows: return rows
    g = gpd.GeoDataFrame(rows, crs=CRS); i, j = g.sindex.query(g.geometry, predicate="dwithin", distance=30); G = nx.Graph(zip(i, j))
    return [rows[k] for c in nx.connected_components(G) if g.length.iloc[list(c)].sum() >= GONE_RUN for k in c]


def area(name, outline):
    import geopandas as gpd, shapely
    city, _ = AREAS[name]; r, z = dem(name); box = shapely.box(*r.bounds); limit = outline[city].intersection(box)
    h = gpd.read_file(B / "nhn.gpkg", bbox=tuple(r.bounds)); h["geometry"] = h.intersection(limit); h = h.explode(index_parts=False)
    h = h[(h.geom_type == "LineString") & (h.length > 1)].reset_index(drop=True); s = pipes(city, r.bounds); s = s[s.intersects(limit)].reset_index(drop=True); water = open_water(r.bounds); lost = lost_rivers()
    v = valley_pipes(r, z, s, [*water, *h.geometry]); rows = []
    for m in join(gone_streams(r, z, h, s, water)):                      # not where the Lost Rivers map has it already
        if near(points([m["geometry"]])[0], lost.geometry, 60).mean() < .5: rows.append(m)
    v = v[near(np.array(v.geometry.interpolate(.5, normalized=True)), lost.geometry, 100) & v.yr.notna()]
    for (_, y), q in v.groupby(["run", "yr"]):
        rows.append(dict(kind="pipe", name="", map=0, y0=int(y), y1=int(y), mm=int(q.d.max()), geometry=shapely.line_merge(shapely.union_all(q.geometry.values))))
    return gpd.GeoDataFrame(rows, crs=CRS)


# --- Commands ---------------------------------------------------------------
def build(a):
    import pandas as pd
    fetch(); o = cities()
    with ProcessPoolExecutor(2) as ex: g = pd.concat(ex.map(area, a.areas.split(","), itertools.repeat(o)), ignore_index=True)      # about 4 GB each at most
    odd = (g.kind == "mapped") & (g.y1 > 0) & (g.y1 < g["map"])       # the sewer is older than the map that shows the stream
    print("left out because the evidence conflicts:", round(g[odd].length.sum() / 1000, 1), "km"); g = g[~odd].copy(); g["geometry"] = g.simplify(1.0)
    for (k), q in g.groupby("kind"): print(k, len(q), "pieces", round(q.length.sum() / 1000, 1), "km; with a pipe date", round(q[q.y0 > 0].length.sum() / 1000, 1), "km")
    gj = json.loads(g.explode(index_parts=False).to_crs(4326).to_json(drop_id=True))
    for f in gj["features"]:
        f["geometry"]["coordinates"] = [[round(x, 5), round(y, 5)] for x, y, *_ in f["geometry"]["coordinates"]]
        f["properties"] = {k: v for k, v in f["properties"].items() if v}
    OUT.write_text(json.dumps({"type": "FeatureCollection", "features": gj["features"]}, separators=(",", ":"))); print(OUT, round(OUT.stat().st_size / 1e3), "KB")


def check(a):
    import shapely
    fetch(); lost = lost_rivers()
    for name in ("west", "check"):
        r, z = dem(name); s = pipes("tor", r.bounds); inner = shapely.box(*r.bounds).buffer(-200).intersection(lost.buffer(1000).union_all())
        wet = [*open_water(r.bounds)]; rnd = shapely.points(np.random.default_rng(0).uniform(inner.bounds[:2], inner.bounds[2:], (20000, 2)))
        for tag, P in (("anywhere", rnd), ("every sewer 0.9 m+", points(s[s.d >= WIDE].geometry)[0]), ("valley rule", points(valley_pipes(r, z, s, wet).geometry)[0])):
            P = P[shapely.within(P, inner)]; print(f"{name:6s} {tag:20s} {len(P) / 100:6.1f} km; within 60 m of a known creek {near(P, lost.geometry, 60).mean():.0%}, 100 m {near(P, lost.geometry, 100).mean():.0%}")


if __name__ == "__main__":
    warnings.filterwarnings("ignore"); p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["build", "check"]); p.add_argument("--areas", default="toronto,mississauga"); a = p.parse_args(); globals()[a.command](a)
