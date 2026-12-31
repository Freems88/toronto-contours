#!/usr/bin/env python3
"""Sandy ground in Toronto and Mississauga, from the same open borehole records as shale.py. Makes the map's sand layer:

  site/data/sand/tint.png    three bands as a picture (web mercator, bounds as in shale.py)
  site/data/sand/grid.json   what the card reads: the band, the share of sand and how many holes it rests on

  python sand.py build       needs the files "python shale.py fetch" makes
  python sand.py test        hides whole 500 m blocks of holes and predicts them from the rest

How it works. For each hole that says what is in at least 80% of the ground from 3 to 12 m down (about one to three
basements), take the share logged mainly as sand or gravel; silt, clay, till and rock are not sand, and below a hole that
ends in rock is rock. Holes in the same 100 m square count once, as their average, so one busy site doesn't outvote its
neighbours. The share at a point is the average of the 12 nearest squares within 700 m, the near ones counting most. Over
50% is "mostly sand", under 15% "little sand", the rest "mixed"; fewer than 5 squares is left blank.

Sites' own reports (shale.py) are not used here. Sources and licences: see shale.py."""
import base64, gzip, json, math, os, sys
import numpy as np
from shale import B, C, EAST, NORTH, NX, NY, ROCK_CODES, ROCK_WORDS, SOUTH, WEST, X0, Y1, city

OUT = "site/data/sand"
TOP, BOTTOM = 3, 12                                       # metres below grade
SANDY, LITTLE = .5, .15                                   # where the bands start and end
NEAR, NEED = 700, 5
WELL_CODES = {"7", "8", "9", "10", "11", "28", "29", "30", "31", "32"}      # MAT1: the sands and gravels
COLOURS = [(118, 138, 150), (240, 226, 178), (217, 142, 34)]     # little sand, mixed, mostly sand


def holes():
    """Every hole that covers the depths: X, Y, share of sand."""
    import pandas as pd, shapely
    area = city(); read = lambda t, **k: pd.read_csv(f"{B}/{t}.csv", low_memory=False, encoding_errors="replace", **k)
    def place(d, x, y): d = d[shapely.contains_xy(area, d[x], d[y])]; return d[[x, y]].set_axis(["X", "Y"], axis=1)
    b = read("BOREHOLE_GEOCOLUMN"); b = place(b[(b.UTM_ZONE == 17) & (b.BH_TYPE == "Borehole")].set_index("BH_ID"), "UTM_EAST", "UTM_NORTH")
    s = read("BOREHOLE_GEOLOGY_STRATUM"); m = s.MATERIAL_1.fillna("").str.strip().str.lower()
    s = pd.DataFrame({"id": s.BOREHOLE_ID, "t": s.TOP_DEPTH, "e": s.BOTTOM_DEPTH, "sand": m.str.contains("sand|gravel") & ~m.str.contains("stone"), "rock": m.isin(ROCK_WORDS)})
    w = read("tblBore_Hole", usecols=["BORE_HOLE_ID", "ZONE", "EAST83", "NORTH83", "UTMRC"])
    w = place(w[(w.ZONE == 17) & w.UTMRC.isin([1, 2, 3, 4])].set_index("BORE_HOLE_ID"), "EAST83", "NORTH83")      # placed within 100 m
    f = pd.concat(c[c.BORE_HOLE_ID.isin(w.index)] for c in read("tblFormation", chunksize=500000))
    k = f.FORMATION_END_DEPTH_UOM.map({"ft": .3048, "inch": .0254}).fillna(1); m = f.MAT1.astype(str).str.replace(".0", "", regex=False)
    f = pd.DataFrame({"id": f.BORE_HOLE_ID, "t": f.FORMATION_TOP_DEPTH * k, "e": f.FORMATION_END_DEPTH * k, "sand": m.isin(WELL_CODES), "rock": m.isin(ROCK_CODES)})
    out = []
    for layers, at in ((s, b), (f, w)):
        q = layers[layers.id.isin(at.index) & (layers.e > layers.t)].copy()
        last = q.sort_values(["id", "e"]).drop_duplicates("id", keep="last"); q.loc[last.index[last.rock], "e"] = np.maximum(last.e[last.rock], BOTTOM)
        q["len"] = (np.minimum(q.e, BOTTOM) - np.maximum(q.t, TOP)).clip(lower=0); q["is"] = q.len * q.sand
        g = q.groupby("id")[["len", "is"]].sum(); g = g[g.len >= .8 * (BOTTOM - TOP)]
        out.append(at.join((g["is"] / g.len).clip(upper=1).rename("sand"), how="inner"))
    d = pd.concat(out, ignore_index=True); return d.assign(X=d.X.astype(float), Y=d.Y.astype(float)), area


def squares(d):
    return d.groupby([(d.X // 100), (d.Y // 100)]).agg(X=("X", "mean"), Y=("Y", "mean"), sand=("sand", "mean")).reset_index(drop=True)


def share(d, Q):
    """Share of sand at each point, nan where too few holes are near."""
    from scipy.spatial import cKDTree
    s = squares(d); dist, i = cKDTree(s[["X", "Y"]].values).query(Q, k=12); w = np.where(dist < NEAR, 1 / (dist + 100), 0)
    v = (w * s.sand.values[i % len(s)]).sum(1) / np.maximum(w.sum(1), 1e-9)
    return np.where((dist < NEAR).sum(1) >= NEED, v, np.nan)


band = lambda p: np.where(np.isnan(p), 0, np.where(p > SANDY, 3, np.where(p < LITTLE, 1, 2)))       # 0 blank


def test():
    import pandas as pd
    d, _ = holes(); block = pd.factorize((d.X // 500).astype(int) * 100003 + (d.Y // 500).astype(int))[0]; says, true = [], []
    print(f"{len(d)} holes in {len(squares(d))} squares")
    for seed in range(1, 6):
        fold = np.random.default_rng(seed).permutation(block.max() + 1)[block] % 8
        for k in range(8):
            h = squares(d[fold == k]); says.append(band(share(d[fold != k], h[["X", "Y"]].values))); true.append(h.sand.values)
    says, true = np.concatenate(says), np.concatenate(true)
    for c, name in ((3, "mostly sand"), (2, "mixed"), (1, "little sand"), (0, "blank")):
        t = true[says == c]; print(f"{name}: {len(t) // 5} squares, {100 * (t > .5).mean():.0f}% over half sand, {100 * (t > 1 / 3).mean():.0f}% over a third, {100 * (t < .15).mean():.0f}% under 15%")
    print(f"everywhere: {100 * (true > .5).mean():.0f}% over half, {100 * (true > 1 / 3).mean():.0f}% over a third, {100 * (true < .15).mean():.0f}% under 15%")


def build():
    import shapely
    from PIL import Image
    from pyproj import Transformer
    from scipy.ndimage import gaussian_filter
    d, area = holes(); utm = Transformer.from_crs(4326, 26917, always_xy=True).transform
    Q = np.stack(np.meshgrid(X0 + C / 2 + np.arange(NX) * C, Y1 - C / 2 - np.arange(NY) * C), -1).reshape(-1, 2)
    inside = shapely.contains_xy(area.buffer(60), *Q.T); p = np.full(NX * NY, np.nan); p[inside] = share(d, Q[inside]); p = p.reshape(NY, NX)
    ok = np.isfinite(p); p = np.where(ok, gaussian_filter(np.where(ok, p, 0), 1.6) / np.maximum(gaussian_filter(ok * 1., 1.6), 1e-9), np.nan)
    b = band(p); n = inside.sum(); print("of the area covered: " + ", ".join(f"{k} {100 * (b == c).sum() / n:.0f}%" for c, k in ((3, "mostly sand"), (2, "mixed"), (1, "little sand"))))
    def cells(lng, lat):
        x, y = utm(*np.meshgrid(lng, lat)); j, i = ((x - X0) // C).astype(int), ((Y1 - y) // C).astype(int)
        return i.clip(0, NY - 1), j.clip(0, NX - 1), (i >= 0) & (i < NY) & (j >= 0) & (j < NX)
    my = lambda lat: math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)); w = round(1500 / .58 * (EAST - WEST)); h = round(w * (my(NORTH) - my(SOUTH)) / math.radians(EAST - WEST))
    i, j, on = cells(WEST + (np.arange(w) + .5) / w * (EAST - WEST), np.degrees(2 * np.arctan(np.exp(my(NORTH) - (np.arange(h) + .5) / h * (my(NORTH) - my(SOUTH)))) - np.pi / 2))
    c = np.where(on, b[i, j], 0); im = np.zeros((h, w, 4), "u1"); im[..., :3] = np.array([(0, 0, 0), *COLOURS])[c]; im[..., 3] = np.where(c > 0, 185, 0)
    os.makedirs(OUT, exist_ok=True); Image.fromarray(im).save(f"{OUT}/tint.png", optimize=True)
    nx, ny = round(960 / .58 * (EAST - WEST)), round(690 / .31 * (NORTH - SOUTH)); i, j, on = cells(WEST + (np.arange(nx) + .5) / nx * (EAST - WEST), NORTH - (np.arange(ny) + .5) / ny * (NORTH - SOUTH))
    v = np.where(on & np.isfinite(p[i, j]), np.round(100 * np.nan_to_num(p[i, j])), 255).astype("u1")
    json.dump({"west": WEST, "south": SOUTH, "east": EAST, "north": NORTH, "nx": nx, "ny": ny, "from": TOP, "to": BOTTOM, "sandy": 100 * SANDY, "little": 100 * LITTLE,
               "share": base64.b64encode(gzip.compress(v.tobytes(), 9, mtime=0)).decode()}, open(f"{OUT}/grid.json", "w"), separators=(",", ":"))
    for f in sorted(os.listdir(OUT)): print(f"{f}: {os.path.getsize(f'{OUT}/{f}') / 1e3:.0f} kB")


if __name__ == "__main__":
    {"build": build, "test": test}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: sys.exit(__doc__))()
