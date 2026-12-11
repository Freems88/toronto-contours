# Toronto 1 m contour map. `make` builds the whole city from scratch.
#   make env          create the conda-forge environment (once)
#   make test         Christie Pits -> Humber test area
#   make city         whole City of Toronto (downloads ~2.6 GB)
#   make bike         cycling network coloured by grade (after make city)
#   make rivers       buried creeks (lost rivers) GeoJSON into site/data
#   make crops        smoothing before/after PNGs
#   make site         copy tiles into site/data for local preview / GitHub Pages
#   make serve        preview at http://localhost:8080 (needs range requests)
#   SIGMA=1.5 make city   change smoothing (Gaussian sigma in metres; 0 = none)

ENV  ?= toronto-contours
RUN  ?= micromamba run -n $(ENV)
SIGMA ?= 2
export SIGMA

.PHONY: all env test city bike rivers crops site serve clean
all: city bike rivers site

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

rivers:
	$(RUN) python contours.py lost-rivers

crops:
	$(RUN) python contours.py smoothing-crops --sigmas 0,1,2,3

site:
	mkdir -p site/data
	cp build/city/contours.pmtiles build/city/hillshade.pmtiles build/city/bike_grades.pmtiles site/data/

serve:
	cd site && npx --yes http-server -p 8080 -c-1 .

clean:
	rm -rf build site/data
