# Toronto and Mississauga 1 m contour map. `make` builds it all from scratch.
#   make env          create the conda-forge environment (once)
#   make test         Christie Pits -> Humber test area
#   make city         Toronto and Mississauga (downloads ~3.8 GB)
#   make bike         cycling network coloured by grade (after make city)
#   make terrain      small terrain-RGB tiles for the 3D view (~0.7 GB read, no 1 m download)
#   make rivers       buried creeks (lost rivers) GeoJSON into site/data
#   make creeks       likely buried creeks and sewer dates into site/data (creeks.py; test areas only so far)
#   make shale        depth to shale from Ontario's open boreholes into site/data/shale (~460 MB download; needs mdbtools)
#   make search       place search index (addresses, corners, places) into site/data/search
#   make crops        smoothing before/after PNGs
#   make site         copy tiles into site/data for local preview / GitHub Pages
#   make serve        preview at http://localhost:8080 (needs range requests)
#   SIGMA=1.5 make city   change smoothing (Gaussian sigma in metres; 0 = none)

ENV  ?= toronto-contours
RUN  ?= micromamba run -n $(ENV)
SIGMA ?= 2
export SIGMA

.PHONY: all env test city bike terrain rivers creeks shale search crops site serve clean
all: city bike terrain rivers shale search site

env:
	micromamba create -y -f environment.yml

test:
	rm -rf build/test
	$(RUN) python contours.py all --area test --hillshade

city:
	rm -rf build/city
	$(RUN) python contours.py all --area city --hillshade

bike:
	$(RUN) python contours.py bike-grades

terrain:
	$(RUN) python contours.py terrain

rivers:
	$(RUN) python contours.py lost-rivers

creeks:
	$(RUN) python creeks.py build

shale:
	$(RUN) python shale.py fetch
	$(RUN) python shale.py build
	$(RUN) python sand.py build

search:
	$(RUN) python contours.py search-index

crops:
	$(RUN) python contours.py smoothing-crops --sigmas 0,1,2,3

site:
	mkdir -p site/data
	cp build/city/contours.pmtiles build/city/hillshade.pmtiles build/city/bike_grades.pmtiles build/city/terrain.pmtiles site/data/

serve:
	cd site && npx --yes http-server -p 8080 -c-1 .

clean:
	rm -rf build site/data
