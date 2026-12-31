# Toronto contours, every metre

**Live map: https://contours.nestforge.ca/**

A free, static, zoomable **1 m contour map of Toronto and Mississauga**, built entirely
from open data. There are no accounts and no server: one `index.html` plus PMTiles files.

- **Contours:** 1 m lines, with heavier 5 m lines and labelled 10 m index lines
- **Optional hillshade:** 2 m multidirectional shading
- **Frontend:** MapLibre GL JS + the `pmtiles` protocol, OpenFreeMap Positron basemap (no API key)

## Data sources and licence

| Data | Source | Licence |
|---|---|---|
| 1 m bare-earth DTM | NRCan High Resolution Digital Elevation Model (HRDEM), CanElevation Series, `hrdem-mosaic-1m` (tile `8_2`), read from the public bucket `s3://canelevation-dem` (ca-central-1) | [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada) |
| City boundary | City of Toronto Open Data, *Regional Municipal Boundary* | [Open Government Licence – Toronto](https://open.toronto.ca/open-data-license/) |
| Mississauga boundary | Statistics Canada, 2021 Census digital boundary file (census subdivision 3521005) | [Statistics Canada Open Licence](https://www.statcan.gc.ca/en/terms-conditions/open-licence) |
| Cycling network | City of Toronto Open Data, *Cycling Network* | [Open Government Licence – Toronto](https://open.toronto.ca/open-data-license/) |
| Place search (addresses, corners, place names) | City of Toronto Open Data, *Address Points (Municipal)* and *Intersection File* | [Open Government Licence – Toronto](https://open.toronto.ca/open-data-license/) |
| Mississauga addresses, corners and parks (place search) | City of Mississauga Open Data, *Address*, *Street Intersection Nodes* and *City Parks* | [City of Mississauga Terms of Use](https://mississauga.maps.arcgis.com/sharing/rest/content/items/961c790805c14d8da258ec91bf4117e3/data), which also bind anyone who takes the data from here |
| Buried creeks ("lost rivers") and 1882 shoreline | Marcel Fortin, U of T Map & Data Library, with the Lost Rivers project and Geohistory-Géohistoire Canada: [*Lost Rivers -- Disappearing Rivers of Toronto*](https://doi.org/10.5683/SP2/2AHETH), Borealis, 2017 | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| Likely buried creeks (our reading, `creeks.py`): mapped streams | NRCan [*National Hydro Network*](https://open.canada.ca/data/en/dataset/a4b190fe-e090-4e6d-881e-b87956c07977), work units 02HB and 02HC, dated 1982 and 1992 here | [Open Government Licence – Canada](https://open.canada.ca/en/open-government-licence-canada) |
| Open water today, and sewer sizes and install dates | City of Toronto Open Data, *Sewer Gravity Mains*, *Topographic Mapping – Waterbodies and Rivers* and *Water Line*; City of Mississauga Open Data, *StormSegment*, *Waterbody* and *Culvert_Ditch* | as above for each city |
| Depth to shale | Government of Ontario, [*Borehole*](https://data.ontario.ca/dataset/borehole) (historical, to 2012) and [*Well Records*](https://data.ontario.ca/dataset/well-records) (to July 2026) | [Open Government Licence – Ontario](https://www.ontario.ca/page/open-government-licence-ontario) |
| Basemap | OpenFreeMap (OpenMapTiles schema, © OpenStreetMap contributors) | ODbL |

**Attribution (used on the map):**
> Contains information licensed under the Open Government Licence – Canada (NRCan HRDEM).
> Contains information licensed under the Open Government Licence – Toronto.
> Contains information licensed under the Open Government Licence – Ontario (boreholes and well records).
> Buried creeks: Lost Rivers / U of T Map & Data Library, CC BY-NC-SA 4.0.
> Basemap © OpenFreeMap, © OpenMapTiles, © OpenStreetMap contributors.

### What the elevation data actually is (checked 2026-12-11)

- **Lidar vintage, Mississauga (checked 2026-12-31):** the mosaic uses the newest survey at each spot. About 43% of
  Mississauga (the north and east, including the airport) is the same 2023 survey as Toronto. About 50% is
  **NRCAN-GTA2015** (2015-04-25) and 7%, in the west, NRCAN-HALTON (2018-06-09). Construction and grading since then don't
  show. Along the lines where the surveys meet there is no overall step: the median is 0.00 m at about 2,200 sample points, and the
  scatter is no larger than the ground's own a few metres away. The Toronto border is 2023 on both sides.
- **Lidar vintage, Toronto:** every bit of land inside the city comes from a single lidar project,
  **TRCA-GTA_2023**. Its STAC acquisition date is 2023-05-11. The only part of the
  buffered city boundary filled by older data is about 457 ha of inner-harbour water
  (from NRCAN-York_2019). That area sits at about 75.0 m and is masked out. The older
  GTA2014 and GTA2015 projects never win anywhere inside the city.
- **Horizontal CRS:** the source is EPSG:3979 (NAD83(CSRS) / Canada Atlas Lambert),
  and the pipeline works in **EPSG:2952** (NAD83(CSRS) / MTM zone 10).
- **Vertical datum:** **CGVD2013** orthometric heights, in metres (per the NRCan STAC
  collection metadata). CGVD2013 heights in Toronto differ by a few decimetres
  from older CGVD28 benchmarks and maps, so expect small offsets against older city
  contour sets.

Why EPSG:2952? MTM zone 10's central meridian (79.5° W) runs through Toronto, so scale
distortion is under 1:10,000 everywhere in the city. A "1 m" pixel really is 1 m. It is
also the City of Toronto's own working grid. UTM 17N would work just as well. I went with
the local grid.

## Rebuild from scratch (macOS)

```sh
brew install micromamba        # or use conda/mamba
make env                       # conda-forge: GDAL, tippecanoe, go-pmtiles, rasterio, scipy…
make test                      # ~1 min: Christie Pits -> Humber
make crops                     # smoothing before/after PNGs in build/crops/
make city                      # both cities: ~3.8 GB download, ~45–60 min on a laptop
make site && make serve        # preview at http://localhost:8080
```

`python contours.py --help` lists the individual steps (`boundary`, `fetch`, `smooth`,
`contour`, `tiles`, `hillshade`, `report`). Each step reads the previous step's output
in `build/<area>/`, and `make city` deletes `build/city` first.

### Pipeline

1. **boundary:** download the Toronto and Mississauga boundaries, join them (closing slivers where the two files disagree) and buffer by 100 m in EPSG:2952.
2. **fetch:** download only the 512×512 blocks of the remote HRDEM COG that touch the
   buffered boundary (4,163 blocks, about 3.8 GB). Then warp locally to EPSG:2952 at 1 m
   (bilinear) and clip, giving `dtm.tif`, a COG.
3. **smooth:** NaN-aware Gaussian blur with **sigma = 2 m** by default (`SIGMA=` to
   change it). Pixels below 75.4 m (the Lake Ontario / harbour surface) are masked, so
   the hydro-flattened water doesn't produce jittery contours.
4. **contour:** `gdal_contour -i 1` gives the `elev`, `is_5m` and `is_10m` attributes,
   then Douglas-Peucker simplification at 0.5 m, segments under 4 m dropped, and a
   reprojection to EPSG:4326 (FlatGeobuf).
5. **tiles:** tippecanoe writes a single layer `contours`. Zooms: 10 m lines from z10,
   5 m lines from z13, 1 m lines from z15, max zoom z16 (MapLibre overzooms past that).
   It writes one `contours.pmtiles` file, and the pipeline also measures a z/x/y
   directory export.
6. **hillshade (optional):** 2 m average with the lake left out, then `gdaldem hillshade -multidirectional`,
   web mercator, WebP MBTiles with overviews, then `pmtiles convert`.

## Depth to shale

An optional layer (`?shale=depth`, or `?shale=asl`), off until someone turns it on. Its lines, every 5 m, show either how far
shale is below today's ground or the height of the top of shale above sea level. Tap the map, or search a place, for the
likely depth there, how sure it is and the nearest boreholes that found rock. `make shale` builds it; `shale.py` says how.

- It covers Toronto and Mississauga. `CITIES` at the top of `shale.py` lists the outlines; its
  comment says how to add a city. Mississauga's outline is Statistics Canada's (2021 census subdivisions, Statistics Canada Open Licence).
- About 10,600 holes that reach rock carry the surface (4,400 in Mississauga). Another 58,000 stop in soil.
- **Tested** by hiding whole 500 m blocks of holes: in "fair" areas (solid lines, 13% of Toronto and 42% of Mississauga) 8 in 10 estimates are
  within 2.4 m, a bit over 3 m when the nearest hole is over 250 m away. In "rough" areas (dashed, 11% and 22%) it's about 6 m.
- Where the holes are too few, the map is left uncoloured with the words "shale probably over 20 m down" (63% of Toronto), from the bedrock surface of NRCan's
  regional [Southern Ontario Surficial 3D Model](https://open.canada.ca/data/dataset/d9d3a8c5-b9a8-f90b-9a3c-a8f4d4027b95)
  (OGL–Canada). In the same test it was right 83% of the time, though that model probably shares some of these boreholes. It
  is not used in Mississauga, where only 9 holes could test it and it was right for 65%. It is too coarse for contours: half its depths there are within 6 m, but 1 in 5 are over 20 m out. The rest is hatched: not enough to go on.
- Boreholes from sites' own geotechnical reports can be added (`python shale.py check`, then `build`). They live in a private
  file, `build/shale/reports.csv`: the surface uses them, but nothing in this repository or on the map lists them. The top
  of `shale.py` has the columns and how far one site's holes are trusted. Within 500 m of a site with three or more
  holes to rock, an open record more than 10 m off that site's level is dropped.
- Checked only against other holes in the same records, not against any site's own geotechnical report.
- **A guide only, not for design.** A site still needs its own boreholes. The records' water levels are left out: most are
  decades old.

## Sandy ground

An optional layer (`?sand=1`), off until someone turns it on, in turn with shale. Three bands show how much of the ground from 3 to
12 m down is logged mainly as sand or gravel. `python sand.py build` makes it from the files `shale.py fetch` downloads; the top of
`sand.py` says how.

- About 27,400 holes cover those depths. **Tested** by hiding whole 500 m blocks: where the map says "mostly sand", 74% of spots
  were over a third sand, against 30% everywhere. Where it says "little sand", 92% were under a third.
- The ground changes from lot to lot, so read it as an area's character. **A guide only, not for design.**

## Bike routes by steepness

`make bike` (`python contours.py bike-grades`) takes both cities' cycling networks and colours
them by grade, using the same smoothed DTM and the same method:

- **Toronto:** the City's **Cycling Network** (Toronto Open Data, OGL–Toronto: 1,581 routes, 839 km).
- **Mississauga:** the City's **CyclingNetwork** layer ([open data](https://data.mississauga.ca/), under
  its [Terms of Use](https://mississauga.maps.arcgis.com/sharing/rest/content/items/961c790805c14d8da258ec91bf4117e3/data):
  681 routes, 465 km). Only built routes are shown (status "Existing" or "Existing - Upgrade");
  the 555 proposed ones are left out, as are two on Eglinton that Toronto's file already has.

How it works:

- Each route gets a 2 m elevation profile, smoothed over 10 m and cut into pieces of
  about 50 m. `grade` is the average climb over each piece, and `max_grade` is the
  steepest 20 m inside it.
- **Bridges:** the DTM is bare earth, so a bridge looks like a plunge into the ravine.
  A dip more than 4 m deep with walls steeper than 25 % (the steepest 15 m) and shorter
  than 600 m is treated as a bridge and replaced by a straight deck. Profiles are
  extended 250 m past each end, so a bridge that is its own segment (the Bloor Viaduct,
  the Leaside Bridge) still gets detected. Such pieces carry `bridge = 1`.
  The deck runs between the tops of the outermost ravine walls; the climb to the top
  looks 20 m ahead, so a ledge partway up a wall doesn't end the deck early (that left
  a false 19 % piece at the Bloor Viaduct's west end until Dec 2026).
- **Underpasses:** where a route passes under a rail or highway bridge, the DTM can keep
  the embankment across the road as a steep hump (Bay, Yonge, Ellis, Eglinton E). The
  same test on the flipped profile, over spans up to 100 m, cuts those humps out. Each
  50 m piece uses whichever cleaned profile (with or without the hump cut) climbs less.
- **Split bridges (Mississauga):** some of its routes are cut partway across a bridge
  (Burnhamthorpe at the Credit River). Those routes are also profiled as part of the longer
  line they belong to, and each piece again keeps the profile that climbs least.
- Legend classes: 0–2 % flat, 2–4 % gentle, 4–6 % moderate, 6–9 % steep, 9 %+ very
  steep. These are common cycling-planning breakpoints, not an official City scale.
- Result (Dec 2026): in Toronto 77 % of the network is under 2 % and 0.8 % (6.4 km) is over 9 %;
  in Mississauga 83 % is under 2 % and 0.3 % (1.4 km) is over 9 %, nearly all of it valley trails.
  The tiles are 4.7 MB.

Limitations: route lines are only as accurate as the City's drawing of them. Where a
trail runs along the foot or edge of a steep bank, a few metres' offset can
inflate its grade. Small bridges, culverts and the odd bridge end can still show a short
false steep blip. Direction isn't shown: the grade is the same both ways.

## Buried creeks (lost rivers)

`make rivers` (`python contours.py lost-rivers`) downloads the Lost Rivers geodatabase from
Borealis (4 MB) and writes `site/data/lost_rivers.geojson` (0.4 MB), which the map loads
directly. It uses the latest "best interpreted" network in that geodatabase
(`BI_Lost_Rivers_20170705`, a revision of the May 2017 shapefile published alongside it),
plus the 1882 lake shoreline (`MDL_1882_Shoreline_wDon_WAMS`).

- `kind`: `buried` (dashed), `surface` (creek still shown on the 2017 map, thin solid) or
  `shore1882` (dotted).
- `first` is the earliest map the creek was traced from, `last` the last topographic map
  (NTS) that still showed it. The readout says "on maps 1851–1931". 0 means unknown.
- `sources` lists the historical maps each piece was traced from (Chewett, Fleming 1851,
  Speight & Van Nostrand 1886, Goad's atlases, NTS sheets 1909–1949 and others), cleaned
  up from the dataset's `sourcelaye` field: researchers' names (Daniel Spring, John
  Wilson, the Lost Rivers project) and editing notes are dropped, and NTS reads as
  "federal topo maps". The readout shows it as a second line, "Traced from …".
- `name` is set for the few pieces whose source names the creek (Lavender Creek,
  Cedarvale Ravine, Burke Brook…). `inferred = 1` marks routes the source calls inferred
  or uncertain, and `documented = 1` those the Lost Rivers walks documented.
- Result: 429 pieces, about 306 km of buried creek, covering the area from
  roughly the Humber to Warden Avenue and from the lake up to about Highway 401. The data has no creek names.
- The GeoJSON is a derivative of a CC BY-NC-SA 4.0 dataset, so that file is shared
  under the same licence (non-commercial, attribution, share-alike). The rest of the
  repository's code and data is unaffected.

Limitations: historical surveys are hand-drawn and georeferenced, so expect lines tens of
metres off, especially in the older maps. They show where a creek used to run, not where
a sewer runs today.

## 3D terrain (exaggerated)

`make terrain` (`python contours.py terrain`) builds `site/data/terrain.pmtiles` (10.6 MB),
Mapbox terrain-RGB in lossless WebP, 512 px tiles, z8–13 (about 7 m per pixel at Toronto,
so no finer than z14 in 256 px terms). It reads the HRDEM mosaic's 4 m overview straight
from S3 with `gdalwarp -ovr 1` (about 0.7 GB of reads), so it doesn't need the 1 m download.

- Heights are stored as metres above the lake (75 m subtracted, 0.1 m steps, lightly
  smoothed). Outside the two cities they ramp down to 0 over 2.5 km, so there's no cliff where
  the tiles end (MapLibre treats missing terrain as 0).
- The map only fetches the file when the **3D terrain** switch is on (one empty HEAD
  request otherwise). It tilts to 60° and offers 2×, 3× (default) and 5× height. The
  compass button resets north and tilt.
- Cost per visit with 3D on: about 0.2–1 MB of terrain tiles for one phone screen
  (measured: 0.2 MB city-wide, 0.6–0.9 MB at neighbourhood zoom), more if you fly around.
  The contours and hillshade it drapes are the same tiles as the 2D map.
- 7 m terrain rounds off narrow features: the 1 m contours stay exact, the 3D surface
  under them is approximate. At steep angles a near ravine rim hides the valley behind it.

## Screen readers, keyboard and place search

The map is visual, so the page also says the height of the ground in words.

- **Find a place** (the magnifier next to the title, `/` from anywhere, or the skip link that
  is the first thing a keyboard or screen reader user reaches) takes an address
  (`100 Queen St W`), a corner (`Bloor and Christie`, `Yonge / Eglinton`) or a place name
  (`Christie Pits`). Choosing a result flies there, drops a pin and says, for example,
  "Bloor St W and Christie St. Ground height about 111 metres above sea level, 36 metres
  above Lake Ontario. The ground slopes down toward the west."
- **Keyboard on the map:** Tab into the map, then arrow keys pan and `+`/`-` zoom
  (MapLibre's own keys). A crosshair marks the centre and, after each move, the height
  there is shown and read out. "Find my location" also reads out your height.
- Announcements go to one hidden `role="status"` region; the hover readout is not a live
  region, so moving a mouse doesn't chatter. Controls have labels, the layer switches are
  real switches, and axe-core reports no WCAG 2.1 A/AA issues.
- **Heights** come from the 3D terrain tiles (7 m, 0.1 m steps; see above), decoded in the
  browser: about 60 KB per area the first time, nothing on plain taps. "About 112 m" is
  rounded to the metre; slope direction compares heights 40 m either side.
- **Search index:** `make search` (`python contours.py search-index`) turns City of Toronto
  address points (522k) and intersections (20k corners), and Mississauga's (150k addresses, 6k corners, its parks), into `site/data/search/`:
  `index.json` (street and place names, 135 KB gzipped) loads when the search opens, then
  each search reads one of 64 shards (about 70 KB gzipped) with house numbers and corners.
  13 MB on disk in all. Mississauga's streets end in ", Mississauga", since many names are in both cities. No geocoding service, no key, and searches never leave the browser.
  `city.json` (15 KB) holds simplified outlines: `rings` is Toronto alone (`shale.py` reads it), `cover` is the whole map, used to say when a place is outside it. `python contours.py city-limits` rebuilds just that file.

## Hill volume (shovel button)

The shovel button by the title measures how much is in a hill. Tap points around its foot
and close the outline. It works on any mound on the map. It runs in the browser on the 3D terrain tiles (z13, ~7 m cells), so it adds no files.

- **Draped base:** the floor under the hill is a smooth surface stretched across the outline,
  solved as Laplace's equation (over-relaxation) with the heights just outside the outline as
  its edge. Volume is the sum of ground minus that surface over the cells inside. This doesn't
  credit a hill on sloping ground with the slope under it.
- **Flat base**, shown for comparison: a level floor at the outline's lowest point.
- Also shown: height of the top above the draped base, footprint, average depth.
- Beare Hill comes out at about 9.2 million m³ (flat base 14 million), 50 m above its
  surroundings; Centennial Park's hill about 0.94 million m³, 27 m. A numpy check of
  Beare (different rasterising and solver) gave 9.1 million.
- It can't see the original ground under fill, so it measures what rises above today's
  surroundings. `?vol=lng,lat~lng,lat~…` opens with an outline measured, for sharing.
  Keyboard: focus the map, Enter adds the centre as a point, Backspace removes one.

## Frontend

`site/index.html` is self-contained. MapLibre and pmtiles are vendored in `site/vendor/`,
so it needs no CDN. Settings sit at the top of the script:

- `DATA_BASE` is where the `.pmtiles` live: `site/data/` by default, or an R2 URL.
- `ZXY = true` serves a z/x/y directory instead of PMTiles.
- The URL hash `#map=zoom/lat/lng` keeps the position for sharing.
  `?int=5` or `?int=10` opens with that interval. `?bike=1` and `?rivers=1` open with
  those layers on, `?3d=3` opens in 3D (2, 3 or 5 is the height exaggeration), `?hs=0` opens with hillshade off, and `?vol=` opens a measured hill outline. The page keeps these in the
  address bar as you change them, so a copied link opens the same view.
- Optional layers (hillshade, bike steepness, buried creeks, 3D terrain) live in one **Layers**
  button. A row only appears when its data file is present; add a new layer as another
  `.layer-row` in `#layers-menu`.
- OG tags: set `og:url` and an absolute `og:image` URL when you deploy.
  Social sites need absolute URLs.

## Hosting

See [HOSTING.md](HOSTING.md) for GitHub Pages and the Cloudflare R2 bucket and CORS setup.

## Known limitations

- **Toronto-only layer:** buried creeks don't cover Mississauga.
- **Lidar vintage:** the surface is spring 2023 in Toronto, and 2015 to 2023 in Mississauga (see above). Construction since then (new
  subdivisions, the Ontario Line, Port Lands re-naturalisation, the new Don mouth) isn't
  reflected.
- **Vertical accuracy:** HRDEM lidar DTMs are typically about ±0.1–0.2 m RMSE in open
  terrain, and worse under dense vegetation and on steep ravine walls. On flat ground a
  1 m contour can move tens of metres sideways when the surface shifts by 10 cm. **Treat
  the 1 m lines as illustrative, not survey-grade.** Don't use them for drainage design,
  flood-risk or property decisions.
- **Smoothing effects:** the Gaussian blur (sigma 2 m) removes curb, kerb and tree-pit
  jitter. It also rounds sharp breaks: the tops and toes of ravine walls, retaining
  walls, rail cuttings and road embankments are softened by a few metres, and features
  narrower than about 4 m (ditches, narrow berms) mostly vanish.
- **Bare-earth artefacts:** the DTM interpolates under buildings and bridges, so
  contours run smoothly through buildings, and underpasses and bridge decks don't appear.
  Hydro-flattened ponds and rivers show as flat areas.
- **Water:** anything below 75.4 m is masked, which hides the lowest beach strips along
  the lakeshore and Toronto Islands. Lake level varies about ±0.5 m from year to year.
- **Edges:** the clip extends 100 m past the outer city limits, and lines stop abruptly there.

## Output sizes (both cities, sigma 2 m, built 2026-12-31)

| Output | Size |
|---|---|
| `contours.pmtiles` (z10–16) | **47.4 MB** |
| `hillshade.pmtiles` (2 m, WebP, z11–16) | **31.3 MB** |
| `bike_grades.pmtiles` (cycling network by grade, z10–16) | **4.7 MB** |
| `lost_rivers.geojson` (buried creeks and 1882 shoreline) | **0.4 MB** |
| `terrain.pmtiles` (3D, terrain-RGB WebP, 7 m, z8–13) | **10.6 MB** |
| `search/` (place search index, 66 JSON files) | **13.4 MB** (5 MB gzipped); about 205 KB per first search |
| z/x/y directory export (uncompressed .pbf) | 59.6 MB in 6,976 files, largest tile 144 KB |
| DTM download from HRDEM | about 3.8 GB (4,163 COG blocks) |
| Intermediate rasters in `build/city/` | about 5.3 GB (safe to delete) |

Everything is far below GitHub Pages' limits (1 GB site, 100 MB per file), so R2 is optional.
