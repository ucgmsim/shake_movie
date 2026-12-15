# shake_movie

Public-facing earthquake videos from SW4 ground-motion simulations, for
QuakeCoRE's outreach channel. One command turns a finished SW4 run into a
1080p MP4 with no per-event settings, so the realtime simulation workflow can
render, and later upload, a movie for every earthquake it simulates.

```
shake-movie SW4_INPUT REALISATION [--intensity-measures intensity_measures.h5] [--output MOVIE.mp4]
```

Next to the movie it writes `MOVIE.json` with the title, place, date,
magnitude and a description for the upload.

## Where it works

New Zealand and Chile. The movie is drawn in the realisation's own projection
(`domain.crs`), and the part of the world its domain is in (a `Region` in
`region.py`) gives the towns, lakes, roads, coastline, inset map, land colours,
time zone and credits. A realisation without a `domain.crs` is read as NZTM, the
workflow's default, but only in New Zealand. These are errors rather than a map
of the wrong place: a domain in neither country, a Chilean one without a CRS, a
CRS that isn't in metres or distorts the domain by over 2%, a coastline with no
land near the domain, and a realisation and SW4 input from different places.

## What it reads

Everything comes from files a workflow run already has. The SW4 input file
says where the rest is:

| File | From | Used for |
|---|---|---|
| `topo` image (z = 0, cycle 0) | SW4 `imagehdf5 mode=topo` | Terrain mesh and hillshade |
| `surf_mag` images (z = 0, e.g. every 0.5 s) | SW4 `imagehdf5 mode=mag` | Shaking, interpolated in time to the frame rate |
| `surf_hmax` image (z = 0, end) | SW4 `imagehdf5 mode=hmax` | Strongest shaking map, without intensity measures |
| SRF (`rupturehdf5`) | the SRF SW4 ran | Fault trace, rupture timing, slip, epicentre |
| Realisation JSON | the workflow | Magnitude, simulated domain and its CRS, event time, coastline |
| `intensity_measures.h5` (`--intensity-measures`) | the workflow's `im-calc` | Strongest shaking map (broadband PGV) |

The workflow's defaults already write these images. They may be in SW4's
original layout (one `patches` dataset) or its ZFP-compressed one (a
`patch0` dataset per image, read through `hdf5plugin`), and at any image
interval: more frequent images only cost more reading. SW4 driven by an SRF slip
rate outputs velocity where its modes say displacement, so `mag` is ground
velocity and `hmax` peak horizontal ground velocity. Velocity becomes
intensity through Worden et al. (2012).

The final map uses the broadband intensity measures when given: RotD50 PGV
(`/PGV/rotd50`) at `im-calc`'s stations, the real ones plus its virtual grid,
leaving out stations inside SW4's absorbing layer (`supergrid_depth_gp > 0`).
PGV is interpolated linearly in its logarithm between stations, and nothing
is drawn beyond them (outside their hull, or over 10 km from any). Without
the file the map falls back to SW4's `hmax`, which is only the low-frequency
motion and underestimates how strongly smaller earthquakes are felt.

The grid is placed on the map exactly as SW4 places it: the PROJ string is
rebuilt the way SW4 assembles it from the `grid` command, with `scale=0.9996`
as `+k_0`. SW4 builds from before October 2026 (ucgmsim/sw4's d79a9945) passed
`+scale`, which PROJ ignores: their images are drawn out of place by 0.04% of the
distance from the grid's origin, about 100 to 400 m at the far corner. The test
fixtures are real SW4 output, and the placement matches a current SW4's own
`lat`/`lon` images to float32 rounding (under 1 m).

## Look

- **Terrain:** a muted hypsometric tint from a lowland green, with a baked
  hillshade and 2x vertical exaggeration. Land and sea come from the coastline,
  never from elevation: NZCVM stores the sea as 0 m, the same height as much of
  the Canterbury Plains. Lakes, including lagoons such as Te Waihora that the
  coastline counts as land, and wide rivers such as Canterbury's braided
  riverbeds come from LINZ's lake and river polygons. State highways are drawn
  as faint light lines on the terrain. In Chile the tint stretches to the Andes'
  6.9 km, and there are lakes and main roads but no rivers.
- **Shaking:** ground velocity in cm/s on one colour scale for the whole
  movie, in magma, see-through at its low end and faint over the sea. The
  scale tops out at the strongest broadband shaking on land (`rotd50` PGV from
  `--intensity-measures`) and spans two decades below it. The legend reads
  "Ground velocity (cm/s)" throughout, ticked at round velocities (1, 2 and 5
  of each decade, thinned to fit the bar, as eqvis_workflow ticks its colour
  bars).
- **Waves:** SW4's low-frequency ground velocity scaled so its strongest on land
  (the largest `mag` value there inside the domain) reaches the broadband peak, so
  stronger waves out at sea are drawn at the top of the scale. SW4's
  low-frequency motion from a Mw 4 peaks around 0.003 cm/s, far below what is
  felt, so drawn as it is it would show nothing; scaled, the waves fill the
  same scale the final map is drawn on.
- **Fault:** drawn grey, turning white as it ruptures ("Fault rupturing").
  Its planes, seen from above, fill in with slip as the rupture runs, on
  matplotlib's `hot`, integrating each SRF point's slip-rate pulse (`SR1`) from
  its onset, as `rupture-view` in rupture_generator does. The final map shows
  the planes as a plain outline instead.
- **Ending:** a north-up map of the strongest broadband shaking on land
  (clipped to the coastline) on the same scale, with the word for each town's
  shaking (GeoNet's Weak, Light, Moderate, Strong, Severe, Extreme, from
  intensity by Worden et al., 2012) printed under its name. Chile's movies use
  the same words: they are plain English for steps of Modified Mercalli
  intensity, and nothing in them is particular to New Zealand. When nothing on
  land reaches "Weak", the map says "Strongest shaking: too weak for most
  people to notice". Without `--intensity-measures`, SW4's low-frequency peak
  (`hmax`) stands in for the broadband.
- **Domain edge:** only the simulated domain is drawn in relief; SW4's
  absorbing layer around it is the same flat, greyed map as everything
  outside, with a dark wall closing the gap under the domain's edge.
- **Branding:** `--branding` draws SeismicNow's header (the logo, "SeismicNow"
  and "UC Earthquake Engineering", from the SeismicNow app's top bar) at the
  top right, with "Computer simulation. Real shaking may differ." beneath it.
  `--branding=HEADER.png` (or `--branding HEADER.png`) draws another PNG or
  JPEG there instead, 46 px tall at 1080p. Without `--branding`, the caption
  sits alone at the top right. The header is
  `shake_movie/branding/seismicnow.svg` (text as outlines), rendered to the
  `seismicnow.png` beside it with `rsvg-convert -z 4`.

## Camera

Every shot is worked out from the rupture and the shaking (`camera.py`):

1. Look across the fault from the side where more people live, keeping north
   within 60 degrees of screen-up. Point sources look north.
2. Frame the ruptured part of the fault plus everywhere on land moving at a
   tenth or more of the strongest ground velocity on land, padded 30%, at least 70 km
   across.
3. Only ever pull back: the framed size is a running maximum.
4. Smooth the path with look-ahead, then evaluate it at every frame through
   monotone splines. The camera glides rather than stepping at SW4's image
   interval.
5. Ease the pitch from 40 to 55 degrees as the view widens, with a slow 12
   degree drift for parallax.

The movie runs: a 4 s title over the whole domain, a 2 s dive to the
epicentre, the simulation in real time, a 3 s tilt up to the map, and a 6 s
hold. Every frame has a north arrow at the bottom right, above an inset map of
the country showing the simulated domain (red) and the hypocentre (star).

## Names

Titles read like "Thursday 26th March Mw 6.3 earthquake". For a realisation
named by a GeoNet public ID (as the realtime workflow names them), the date
(NZ time) and the place ("5 km west of Masterton") come from
[GeoNet's quake API](https://api.geonet.org.nz). Otherwise the date is the
realisation's `metadata.event_time`, in the country's time zone (NZ time, or
`America/Santiago`), and left out if that is missing or null. GeoNet is only
asked about New Zealand. Scenarios and earthquakes elsewhere get their place
from [Nominatim](https://nominatim.org) reverse geocoding ("Hurunui District,
Canterbury"). Neither needs a key; a movie makes at most one request to each,
identified by this tool's User-Agent. Offshore, or without a network
(`--offline`), the place is given relative to the nearest sizeable town in the
vendored town list.

## Rendering on CPUs

VTK renders off-screen through Mesa (EGL or OSMesa, llvmpipe) where there is
no GPU, as on HPC nodes. The terrain texture is uploaded once per worker, and
each frame only swaps a small shaking texture on a second copy of the terrain.
Mesh size dominates the cost, so a coarser mesh takes over once the camera is
more than 180 km out. Frames are split across worker processes (`--workers`,
by default the CPUs available) and piped straight into ffmpeg, one segment
each, then joined without re-encoding.

The container needs `ffmpeg` and Mesa (`libegl1 libegl-mesa0
libgl1-mesa-dri`, or `libosmesa6`).

## Data

- Coastline: the velocity model's nzcvm coastline when the realisation names
  one that exists. Otherwise [LINZ NZ Coastlines and Islands Polygons
  (Topo 1:150k)](https://data.linz.govt.nz/layer/1153), CC BY 3.0 NZ,
  downloaded once to `~/.cache/shake_movie`.
- Lakes (`shake_movie/nz_lakes.wkb.gz`): [LINZ NZ Lake Polygons (Topo
  1:50k)](https://data.linz.govt.nz/layer/50293), CC BY 4.0, keeping lakes of
  0.25 km^2 or more with outlines simplified to 20 m.
- Rivers (`shake_movie/nz_rivers.wkb.gz`): [LINZ NZ River Polygons (Topo
  1:50k)](https://data.linz.govt.nz/layer/50328), CC BY 4.0, keeping pieces of
  0.1 km^2 or more with outlines simplified to 30 m.
- Roads (`shake_movie/nz_highways.wkb.gz`): the state highways of [LINZ NZ
  Road Centrelines (Topo 1:50k)](https://data.linz.govt.nz/layer/50329), CC BY
  4.0, simplified to 20 m.
- Towns (`shake_movie/nz_places.csv`): cities, towns and villages with a
  population from OpenStreetMap, © OpenStreetMap contributors, ODbL 1.0.
- Places and dates: GeoNet and OpenStreetMap Nominatim, as above.

In Chile, from 15 to 58 degrees south with the neighbouring ground:

- Coastline (`shake_movie/chile_coastline.wkb.gz`): USGS's [Global
  Islands](https://doi.org/10.5066/P91ZCSGM), public domain, the mainland and
  islands of 2 km^2 or more, simplified to 200 m. It draws the map around SW4's
  grid and the inset, as a velocity model's coastline may stop not far outside
  its domain, and SW4's grid too when there is no velocity model's.
- Lakes (`shake_movie/chile_lakes.wkb.gz`):
  [HydroLAKES 1.0](https://www.hydrosheds.org/products/hydrolakes) (Messager et
  al., 2016), CC BY 4.0, lakes and reservoirs of 1 km^2 or more, simplified to
  100 m.
- Roads (`shake_movie/chile_highways.wkb.gz`): [Natural
  Earth](https://www.naturalearthdata.com) 1:10m roads, public domain. They are
  generalised, so up to a few km out.
- Towns (`shake_movie/chile_places.csv`): [GeoNames](https://www.geonames.org)
  places of 1000 people or more, CC BY 4.0.

The final map credits SW4 and the country's sources, other than Natural Earth,
which asks for no credit.

## Development

```
uv sync --all-extras --dev
uvx lefthook install
uv run pytest
```

The render tests need ffmpeg and an OpenGL driver (Mesa is enough), and skip
without them. `tests/fake_sw4.py` writes files in SW4's layouts for building
test runs.
