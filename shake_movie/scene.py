"""Everything drawn in a shake movie, prepared once before rendering.

The terrain is SW4's own `topo` image, on SW4's (rotated) grid. Land and sea
come from a coastline (the nzcvm one the velocity model was built with, or the
region's), not from elevation: NZCVM stores the sea as 0 m, the same height as
much of the Canterbury Plains. Lakes, rivers, roads and towns come from the map
data of the region the simulation is in (`region.py`); the lakes also cover
lagoons such as Te Waihora that the coastline counts as land. Beyond the SW4
grid the map continues as flat context, so the coastline still frames the
simulation.
"""

import csv
import dataclasses
import gzip
import os
import urllib.request
from collections.abc import Callable
from importlib import resources
from pathlib import Path

import h5py
import matplotlib
import numpy as np
import numpy.typing as npt
import shapely
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from pyproj import Transformer
from scipy import ndimage

from shake_movie import palette
from shake_movie.region import Region, same_crs
from shake_movie.sw4_images import GridGeometry

LINZ_COASTLINE_URL = "https://www.dropbox.com/scl/fi/zkohh794y0s2189t7b1hi/NZ.gmt?rlkey=02011f4morc4toutt9nzojrw1&st=vpz2ri8x&dl=1"
"""LINZ's NZ Coastlines and Islands Polygons (Topo 1:150k), CC BY 3.0 NZ, as
GMT rings. The same copy `ucgmsim/workflow` reads its coastline from."""

TEXTURE_MAX_PIXELS = 4096
"""Longest side of the terrain texture; GPUs and llvmpipe accept 8192+."""
WAVE_MAX_PIXELS = 1024
"""Longest side of the per-frame shaking texture."""
MESH_SPACING = 640.0
"""Target spacing (m) of the close-up terrain mesh; the far mesh is twice
this. Rendering cost on CPU is dominated by mesh size."""
TOWN_PAD = 200e3
"""How far outside the SW4 grid towns may be labelled (m)."""
CONTEXT_RESOLUTION = 500.0
"""Resolution of the flat context map (m)."""
PixelMap = Callable[
    [npt.NDArray[np.float64], npt.NDArray[np.float64]],
    tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]],
]
"""Maps projected `(easting, northing)` arrays to raster `(column, row)` pixels,
with pixel centres at integer coordinates."""

HILLSHADE_EXAGGERATION = 2.0
"""Vertical exaggeration of the baked hillshade."""
HILLSHADE_STRENGTH = 0.55
"""How strongly the hillshade darkens and lightens the land tint."""
LIGHT_AZIMUTH, LIGHT_ALTITUDE = 315.0, 42.0
"""Sun position for the hillshade (degrees): low from the north-west."""
OUTSIDE_DIM = 0.45
"""How far ground outside the simulated domain is greyed and darkened."""
POINT_SOURCE_LENGTH = 3e3
"""Ruptures shorter than this (m) are drawn as an epicentre only."""
INSET_TOLERANCE = 2_000.0
"""How far (m) the inset's simplified coastline may stray from the real one."""
INSET_MIN_AREA = 30e6
"""Smallest island (m^2) drawn on the inset map."""
ROAD_WIDTH = 120.0
"""Width (m) roads are drawn on the terrain; never under a texture pixel."""
SLIP_SAMPLES = 32
"""Samples kept of each SRF point's slip history, spread over its own pulse."""
MAX_SLIP_CELLS = 5000
"""Most fault cells drawn slipping; larger SRFs are drawn in blocks of points."""
FOOTPRINT_CLOSING = 250.0
"""Gap (m) between neighbouring fault planes closed when outlining them."""
FOOTPRINT_SPACING = 250.0
"""Spacing (m) of points along the fault planes' outline, for draping it."""


@dataclasses.dataclass
class Town:
    """A town to label."""

    name: str
    """Display name."""
    population: int
    """Population, used to rank labels."""
    easting: float
    """Map easting (m)."""
    northing: float
    """Map northing (m)."""


def load_towns(region: Region, crs: str) -> list[Town]:
    """Load a region's vendored town list.

    Parameters
    ----------
    region : Region
        The region.
    crs : str
        The map's projection.

    Returns
    -------
    list[Town]
        Towns, largest first.
    """
    to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    text = resources.files("shake_movie").joinpath(region.places).read_text()
    rows = csv.DictReader(
        line for line in text.splitlines() if not line.startswith("#")
    )
    towns = []
    for row in rows:
        easting, northing = to_map.transform(
            float(row["longitude"]), float(row["latitude"])
        )
        towns.append(Town(row["name"], int(row["population"]), easting, northing))
    return sorted(towns, key=lambda town: -town.population)


def _read_gmt_rings(path: Path, crs: str) -> shapely.Geometry:
    """Read a GMT multi-segment file of lon/lat rings as land polygons."""
    to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
    polygons, ring = [], []
    for line in [*path.read_text().splitlines(), ">"]:
        if line.startswith("#"):
            continue
        if line.startswith(">"):
            if len(ring) >= 4:
                lon, lat = np.asarray(ring).T
                polygons.append(
                    shapely.Polygon(np.column_stack(to_map.transform(lon, lat)))
                )
            ring = []
        elif line.strip():
            ring.append([float(value) for value in line.split()[:2]])
    return shapely.MultiPolygon(polygons)


def load_coastline(path: Path, crs: str) -> shapely.Geometry:
    """Load land polygons for the map.

    Parameters
    ----------
    path : Path
        Either an nzcvm coastline (`*.wkb.gz`, gzipped WKB polygons in the CRS
        their SRID names, or the map's without one) or a GMT multi-segment file
        of lon/lat rings, such as LINZ's.
    crs : str
        The map's projection.

    Returns
    -------
    shapely.Geometry
        Land polygons in map coordinates.
    """
    if path.suffix == ".gmt":
        return _read_gmt_rings(path, crs)
    with gzip.open(path) as handle:
        land = shapely.from_wkb(handle.read())
    srid = shapely.get_srid(land)
    return _reproject(land, f"EPSG:{srid}", crs) if srid else land


def _reproject(geometry: shapely.Geometry, source: str, crs: str) -> shapely.Geometry:
    """Reproject a geometry, leaving it untouched if it is in `crs` already."""
    if same_crs(source, crs):
        return geometry
    to_map = Transformer.from_crs(source, crs, always_xy=True)
    return shapely.transform(geometry, to_map.transform, interleaved=False)


def inset_outline(
    coastline: shapely.Geometry, bounds: tuple[float, float, float, float]
) -> list[npt.NDArray[np.float64]]:
    """Simplify the coastline to the land drawn on the inset map.

    Parameters
    ----------
    coastline : shapely.Geometry
        Land polygons in map coordinates.
    bounds : tuple[float, float, float, float]
        Map bounds `(min_e, min_n, max_e, max_n)` of the inset map.

    Returns
    -------
    list[np.ndarray]
        Each island's outline, `(n, 2)` map points, within `bounds`.
    """
    land = shapely.simplify(shapely.clip_by_rect(coastline, *bounds), INSET_TOLERANCE)
    return [
        np.asarray(polygon.exterior.coords)
        for polygon in shapely.get_parts(land)
        if isinstance(polygon, shapely.Polygon) and polygon.area >= INSET_MIN_AREA
    ]


def _load_vendored(name: str, region: Region, crs: str) -> shapely.Geometry:
    """Load one of a region's vendored gzipped WKB geometries from the package."""
    data = resources.files("shake_movie").joinpath(name).read_bytes()
    return _reproject(shapely.from_wkb(gzip.decompress(data)), region.crs, crs)


def load_water(region: Region, crs: str) -> shapely.Geometry:
    """Load a region's vendored lakes and rivers together.

    Parameters
    ----------
    region : Region
        The region.
    crs : str
        The map's projection.

    Returns
    -------
    shapely.Geometry
        Lake and river polygons in map coordinates.
    """
    return shapely.union_all(
        [_load_vendored(name, region, crs) for name in region.water]
    )


def load_roads(region: Region, crs: str) -> shapely.Geometry:
    """Load a region's vendored main roads.

    Parameters
    ----------
    region : Region
        The region.
    crs : str
        The map's projection.

    Returns
    -------
    shapely.Geometry
        Road centrelines in map coordinates.
    """
    return _load_vendored(region.roads, region, crs)


def region_coastline(region: Region) -> Path:
    """Find a region's own coastline.

    Parameters
    ----------
    region : Region
        The region.

    Returns
    -------
    Path
        The vendored coastline, or LINZ's, downloaded, for New Zealand.
    """
    if region.coastline is None:
        return download_coastline()
    return Path(str(resources.files("shake_movie").joinpath(region.coastline)))


def cache_directory() -> Path:
    """Find where downloaded map data is kept.

    Returns
    -------
    Path
        `$XDG_CACHE_HOME/shake_movie`, or `~/.cache/shake_movie`.
    """
    root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
    return Path(root) / "shake_movie"


def download_coastline() -> Path:
    """Fetch LINZ's New Zealand coastline, once.

    Returns
    -------
    Path
        The cached `NZ.gmt` file.
    """
    path = cache_directory() / "NZ.gmt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part")
        with urllib.request.urlopen(LINZ_COASTLINE_URL, timeout=120) as source:
            partial.write_bytes(source.read())
        partial.replace(path)
    return path


def rasterise(
    polygons: list[list[npt.NDArray[np.float64]]], shape: tuple[int, int]
) -> npt.NDArray[np.float32]:
    """Rasterise polygons given in pixel coordinates, with antialiased edges.

    Parameters
    ----------
    polygons : list[list[np.ndarray]]
        Each polygon's rings as `(n, 2)` arrays of (column, row) pixel
        coordinates: the exterior, then any holes.
    shape : tuple[int, int]
        Raster shape `(rows, columns)`.

    Returns
    -------
    np.ndarray
        Coverage fraction in [0, 1] for each pixel.
    """
    canvas, axes = _raster_canvas(shape)
    for rings in polygons:
        vertices = np.concatenate(rings)
        codes = np.concatenate(
            [
                [MplPath.MOVETO]
                + [MplPath.LINETO] * (len(ring) - 2)
                + [MplPath.CLOSEPOLY]
                for ring in rings
            ]
        )
        # add_artist, not add_patch: the limits are fixed, and updating them
        # for every polygon dominates the cost with hundreds of lakes.
        axes.add_artist(
            PathPatch(MplPath(vertices, codes), facecolor="white", edgecolor="none")
        )
    canvas.draw()
    return (np.asarray(canvas.buffer_rgba())[..., 0] / 255).astype(np.float32)


def _raster_canvas(shape: tuple[int, int]) -> tuple[FigureCanvasAgg, Axes]:
    """Make a black canvas with one pixel per raster cell, rows running down."""
    rows, columns = shape
    figure = Figure(figsize=(columns / 100, rows / 100), dpi=100)
    canvas = FigureCanvasAgg(figure)
    axes = figure.add_axes((0, 0, 1, 1))
    axes.set_xlim(-0.5, columns - 0.5)
    axes.set_ylim(rows - 0.5, -0.5)
    axes.axis("off")
    figure.patch.set_facecolor("black")
    return canvas, axes


def line_coverage(
    lines: shapely.Geometry,
    bounds: tuple[float, float, float, float],
    to_pixels: PixelMap,
    shape: tuple[int, int],
    width: float,
) -> npt.NDArray[np.float32]:
    """Rasterise lines, such as roads, onto a grid, with antialiased edges.

    Parameters
    ----------
    lines : shapely.Geometry
        Lines in map coordinates.
    bounds : tuple[float, float, float, float]
        Map bounds `(min_e, min_n, max_e, max_n)` covering the grid.
    to_pixels : PixelMap
        Maps projected `(easting, northing)` arrays to `(column, row)` pixels.
    shape : tuple[int, int]
        Grid shape `(rows, columns)`.
    width : float
        Line width (pixels).

    Returns
    -------
    np.ndarray
        Fraction of each grid point the lines cover, in [0, 1].
    """
    segments = []
    for line in shapely.get_parts(shapely.clip_by_rect(lines, *bounds)):
        if line.geom_type != "LineString" or line.is_empty:
            continue
        coordinates = np.asarray(line.coords)
        column, row = to_pixels(coordinates[:, 0], coordinates[:, 1])
        segments.append(np.column_stack([column, row]))
    canvas, axes = _raster_canvas(shape)
    # Agg draws widths in points; at 100 dpi a pixel is 0.72 points.
    axes.add_collection(
        LineCollection(
            segments, colors="white", linewidths=width * 0.72, capstyle="round"
        )
    )
    canvas.draw()
    return (np.asarray(canvas.buffer_rgba())[..., 0] / 255).astype(np.float32)


def coverage(
    polygons: shapely.Geometry,
    bounds: tuple[float, float, float, float],
    to_pixels: PixelMap,
    shape: tuple[int, int],
) -> npt.NDArray[np.float32]:
    """Rasterise polygons, such as land or water, onto a grid.

    Parameters
    ----------
    polygons : shapely.Geometry
        Polygons in map coordinates.
    bounds : tuple[float, float, float, float]
        Map bounds `(min_e, min_n, max_e, max_n)` covering the grid.
    to_pixels : PixelMap
        Maps projected `(easting, northing)` arrays to `(column, row)` pixels.
    shape : tuple[int, int]
        Grid shape `(rows, columns)`.

    Returns
    -------
    np.ndarray
        Fraction of each grid point the polygons cover, in [0, 1].
    """
    clipped = shapely.clip_by_rect(polygons, *bounds)
    pixel_polygons = []
    for polygon in shapely.get_parts(clipped):
        if polygon.geom_type != "Polygon" or polygon.is_empty:
            continue
        rings = []
        for ring in (polygon.exterior, *polygon.interiors):
            coordinates = np.asarray(ring.coords)
            column, row = to_pixels(coordinates[:, 0], coordinates[:, 1])
            rings.append(np.column_stack([column, row]))
        pixel_polygons.append(rings)
    return rasterise(pixel_polygons, shape)


def hillshade(
    elevation: npt.NDArray[np.float32], spacing: float, azimuth: float
) -> npt.NDArray[np.float32]:
    """Shade terrain on SW4's rotated grid, lit from the north-west on the map.

    Parameters
    ----------
    elevation : np.ndarray
        Elevation (m) on the grid, `(i, j)` along SW4's x and y.
    spacing : float
        Grid spacing (m).
    azimuth : float
        Bearing of SW4's x axis (degrees).

    Returns
    -------
    np.ndarray
        Lambertian shade in [0, 1].
    """
    dz_dx, dz_dy = np.gradient(elevation * HILLSHADE_EXAGGERATION, spacing)
    az = np.radians(azimuth)
    dz_de = dz_dx * np.sin(az) + dz_dy * np.cos(az)
    dz_dn = dz_dx * np.cos(az) - dz_dy * np.sin(az)
    light_az, light_alt = np.radians(LIGHT_AZIMUTH), np.radians(LIGHT_ALTITUDE)
    light = np.array(
        [
            np.sin(light_az) * np.cos(light_alt),
            np.cos(light_az) * np.cos(light_alt),
            np.sin(light_alt),
        ]
    )
    shade = (-dz_de * light[0] - dz_dn * light[1] + light[2]) / np.sqrt(
        dz_de**2 + dz_dn**2 + 1
    )
    return np.clip(shade, 0.0, 1.0).astype(np.float32)


def hex_rgb(colour: str) -> npt.NDArray[np.float32]:
    """Convert a hex colour to RGB floats.

    Parameters
    ----------
    colour : str
        Hex colour, e.g. `#5f8197`.

    Returns
    -------
    np.ndarray
        RGB in [0, 1].
    """
    return np.array(matplotlib.colors.to_rgb(colour), dtype=np.float32)


def tint(
    elevation: npt.NDArray[np.float32],
    land: npt.NDArray[np.float32],
    water: npt.NDArray[np.float32],
    shade: npt.NDArray[np.float32] | None,
    spacing: float,
    stops: tuple[tuple[float, str], ...],
) -> npt.NDArray[np.float32]:
    """Colour terrain: hypsometric tint on land, sea darkening offshore.

    Parameters
    ----------
    elevation : np.ndarray
        Elevation (m).
    land : np.ndarray
        Land fraction.
    water : np.ndarray
        Lake and river fraction.
    shade : np.ndarray | None
        Hillshade, or None for flat ground.
    spacing : float
        Cell size (m), for the offshore distance.
    stops : tuple[tuple[float, str], ...]
        Land colour by elevation (m).

    Returns
    -------
    np.ndarray
        RGB in [0, 1], shape `elevation.shape + (3,)`.
    """
    top = stops[-1][0]
    rgb_land = palette.land_cmap(stops)(np.clip(elevation, 0, top) / top)[
        ..., :3
    ].astype(np.float32)
    if shade is not None:
        flat = np.sin(np.radians(LIGHT_ALTITUDE))
        rgb_land = np.clip(
            rgb_land * (1 + HILLSHADE_STRENGTH * (shade - flat))[..., None], 0, 1
        )
    offshore = ndimage.distance_transform_edt(land < 0.5) * spacing
    k = np.clip(offshore / palette.SEA_FADE_DISTANCE, 0, 1)[..., None]
    rgb_sea = hex_rgb(palette.SEA_NEAR) * (1 - k) + hex_rgb(palette.SEA_FAR) * k
    a = land[..., None]
    rgb = rgb_land * a + rgb_sea * (1 - a)
    w = (water * land)[..., None]
    return rgb * (1 - w) + hex_rgb(palette.LAKE) * w


def dim(
    rgb: npt.NDArray[np.float32], amount: npt.NDArray[np.float32]
) -> npt.NDArray[np.float32]:
    """Grey and darken ground outside the simulated domain.

    Parameters
    ----------
    rgb : np.ndarray
        RGB in [0, 1].
    amount : np.ndarray
        0 inside the domain, 1 outside.

    Returns
    -------
    np.ndarray
        The dimmed colours.
    """
    grey = rgb.mean(-1, keepdims=True)
    dimmed = (rgb * 0.35 + grey * 0.65) * (1 - OUTSIDE_DIM * 0.7)
    a = amount[..., None]
    return rgb * (1 - a) + dimmed * a


def _cell_corners(centres: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Corners of the cells around a grid of cell centres, extrapolated at the edges.

    Parameters
    ----------
    centres : np.ndarray
        Cell centres `(rows, columns, 2)`, at least two each way.

    Returns
    -------
    np.ndarray
        Cell corners `(rows + 1, columns + 1, 2)`.
    """

    def _pad(grid: npt.NDArray[np.float64], axis: int) -> npt.NDArray[np.float64]:
        """Extend a grid by one cell at each end of an axis, linearly."""
        first = 2 * np.take(grid, [0], axis) - np.take(grid, [1], axis)
        last = 2 * np.take(grid, [-1], axis) - np.take(grid, [-2], axis)
        return np.concatenate([first, grid, last], axis=axis)

    padded = _pad(_pad(centres, 0), 1)
    return (padded[:-1, :-1] + padded[1:, :-1] + padded[:-1, 1:] + padded[1:, 1:]) / 4


@dataclasses.dataclass
class Slip:
    """How far the fault has slipped over time, from the SRF's slip-rate pulses."""

    corners: list[npt.NDArray[np.float64]]
    """Per SRF plane: map corners of the cells drawn, `(rows + 1, columns + 1,
    2)`, the first row shallowest. A cell is one SRF point, or a block of them
    for SRFs with more than `MAX_SLIP_CELLS` points."""
    cell: npt.NDArray[np.int64]
    """The cell each SRF point lies in, numbering the planes' cells in turn,
    row by row."""
    onset: npt.NDArray[np.float32]
    """When each point starts to slip (s)."""
    duration: npt.NDArray[np.float32]
    """How long each point's slip-rate pulse lasts (s)."""
    history: npt.NDArray[np.float32]
    """Each point's slip so far, `(points, SLIP_SAMPLES)`, sampled evenly from
    its onset to the end of its pulse."""
    peak: float
    """Largest slip of any cell once the rupture is over."""

    def at(self, time: float) -> npt.NDArray[np.float64]:
        """Each cell's mean slip at a time.

        Parameters
        ----------
        time : float
            Simulation time (s).

        Returns
        -------
        np.ndarray
            Slip so far of each cell, in the SRF's units.
        """
        last = SLIP_SAMPLES - 1
        elapsed = time - self.onset
        position = np.where(
            self.duration > 0,
            elapsed / np.maximum(self.duration, 1e-9) * last,
            last,
        )
        position = np.clip(position, 0, last)
        below = np.minimum(position.astype(np.int64), last - 1)
        fraction = position - below
        rows = np.arange(len(self.history))
        slipped = (
            self.history[rows, below] * (1 - fraction)
            + self.history[rows, below + 1] * fraction
        )
        slipped = np.where(elapsed >= 0, slipped, 0.0)
        cells = int(self.cell.max()) + 1
        return np.bincount(self.cell, slipped, cells) / np.bincount(
            self.cell, minlength=cells
        )

    @classmethod
    def from_points(
        cls,
        points: npt.NDArray[np.void],
        rates: npt.NDArray[np.float32],
        shapes: list[tuple[int, int]],
        crs: str,
    ) -> "Slip | None":
        """Build the slip history from an SRF's points and slip rates.

        Parameters
        ----------
        points : np.ndarray
            The SRF's `POINTS` records.
        rates : np.ndarray
            The SRF's `SR1` slip rates: each point's pulse in turn, `NT1`
            samples `DT` apart from its `TINIT`.
        shapes : list[tuple[int, int]]
            Each plane's `(NDIP, NSTK)`.
        crs : str
            The map's projection.

        Returns
        -------
        Slip | None
            The slip history, or None if a plane is too thin to draw.
        """
        if any(min(shape) < 2 for shape in shapes):
            return None
        to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        block = max(1, int(np.ceil(np.sqrt(len(points) / MAX_SLIP_CELLS))))
        corners, cell, offset, cells = [], [], 0, 0
        for ndip, nstk in shapes:
            plane = points[offset : offset + ndip * nstk]
            offset += ndip * nstk
            easting, northing = to_map.transform(plane["LON"], plane["LAT"])
            centres = np.stack([easting, northing], axis=-1).reshape(ndip, nstk, 2)
            fine = _cell_corners(centres)
            rows = np.minimum(np.arange(-(-ndip // block) + 1) * block, ndip)
            columns = np.minimum(np.arange(-(-nstk // block) + 1) * block, nstk)
            corners.append(fine[np.ix_(rows, columns)])
            i, j = np.divmod(np.arange(ndip * nstk), nstk)
            cell.append(cells + (i // block) * (len(columns) - 1) + j // block)
            cells += (len(rows) - 1) * (len(columns) - 1)

        total = np.sqrt(
            sum(
                points[name].astype(np.float64) ** 2
                for name in ("SLIP1", "SLIP2", "SLIP3")
                if name in (points.dtype.names or ())
            )
        )
        counts = points["NT1"].astype(np.int64)
        dt = points["DT"].astype(np.float64)
        starts = np.concatenate([[0], np.cumsum(counts)])
        history = np.empty((len(points), SLIP_SAMPLES), np.float32)
        steps = np.linspace(0.0, 1.0, SLIP_SAMPLES)
        for k, (start, count) in enumerate(
            zip(starts[:-1].tolist(), counts.tolist(), strict=True)
        ):
            pulse = np.concatenate([[0.0], np.cumsum(rates[start : start + count])])
            if count == 0 or not pulse[-1] > 0:
                # No pulse to follow: the point slips all at once.
                history[k] = np.where(steps > 0, total[k], 0.0)
                counts[k] = 0
                continue
            history[k] = np.interp(steps * count, np.arange(count + 1), pulse) * (
                total[k] / pulse[-1]
            )
        cell_index = np.concatenate(cell)
        final = np.bincount(cell_index, total, cells) / np.bincount(
            cell_index, minlength=cells
        )
        return cls(
            corners,
            cell_index,
            points["TINIT"].astype(np.float32),
            (counts * dt).astype(np.float32),
            history,
            float(final.max()),
        )


@dataclasses.dataclass
class Rupture:
    """The fault as it ruptures, from the SRF SW4 ran."""

    segments: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]]
    """Per SRF plane: the map `(n, 2)` top-edge polyline and when each point
    along it starts to rupture (s)."""
    hypocentre: npt.NDArray[np.float64]
    """Map position of the first point to rupture (the epicentre)."""
    end_time: float
    """When the last point starts to rupture (s)."""
    planes: list[npt.NDArray[np.float64]] = dataclasses.field(default_factory=list)
    """Per SRF plane: the map `(n, 2)` outline of its surface projection, the
    top edge then the bottom edge back."""
    slip: Slip | None = None
    """How far the fault has slipped over time, if the SRF has slip rates."""

    @property
    def is_point(self) -> bool:
        """Whether the rupture is too short to draw as a line.

        Returns
        -------
        bool
            True for ruptures shorter than `POINT_SOURCE_LENGTH`.
        """
        length = sum(
            float(np.hypot(*np.diff(line, axis=0).T).sum()) for line, _ in self.segments
        )
        return length < POINT_SOURCE_LENGTH

    def footprint(self) -> list[npt.NDArray[np.float64]]:
        """Outline the planes' surface projections together, as one shape.

        Returns
        -------
        list[np.ndarray]
            Closed map rings `(n, 2)`, exteriors and holes alike, with points
            every `FOOTPRINT_SPACING`.
        """
        union = shapely.union_all(
            [shapely.Polygon(outline).buffer(0) for outline in self.planes]
        )
        closed = union.buffer(FOOTPRINT_CLOSING, join_style="mitre").buffer(
            -FOOTPRINT_CLOSING, join_style="mitre"
        )
        return [
            np.asarray(shapely.segmentize(ring, FOOTPRINT_SPACING).coords)
            for polygon in shapely.get_parts(closed)
            if not polygon.is_empty
            for ring in (polygon.exterior, *polygon.interiors)
        ]

    def ruptured(self, time: float) -> list[npt.NDArray[np.float64]]:
        """Return the parts of the fault that have ruptured by `time`.

        Parameters
        ----------
        time : float
            Simulation time (s).

        Returns
        -------
        list[np.ndarray]
            Polylines of the ruptured parts.
        """
        parts = []
        for line, start in self.segments:
            indices = np.flatnonzero(start <= time)
            gaps = np.flatnonzero(np.diff(indices) > 1) + 1
            parts.extend(line[run] for run in np.split(indices, gaps) if run.size > 1)
        return parts

    @classmethod
    def from_srf(cls, path: Path, crs: str) -> "Rupture":
        """Read the rupture from an SW4 `rupturehdf5` SRF file.

        Parameters
        ----------
        path : Path
            The SRF HDF5 file.
        crs : str
            The map's projection.

        Returns
        -------
        Rupture
            The rupture.
        """
        with h5py.File(path, "r") as handle:
            planes = np.atleast_1d(handle.attrs["PLANE"])
            points = handle["POINTS"][:]
            rates = handle["SR1"][:] if "SR1" in handle else None
        to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        segments, outlines = [], []
        offset = 0
        for plane in planes:
            nstk, ndip = int(plane["NSTK"]), int(plane["NDIP"])
            block = points[offset : offset + nstk * ndip]
            offset += nstk * ndip
            # SRF lists each plane's points with along-strike varying fastest,
            # so the first row is the shallowest.
            tinit = block["TINIT"].reshape(ndip, nstk).min(axis=0)
            easting, northing = to_map.transform(
                block["LON"][:nstk], block["LAT"][:nstk]
            )
            segments.append(
                (np.column_stack([easting, northing]), tinit.astype(np.float64))
            )
            bottom_e, bottom_n = to_map.transform(
                block["LON"][-nstk:][::-1], block["LAT"][-nstk:][::-1]
            )
            outlines.append(
                np.column_stack(
                    [
                        np.concatenate([easting, bottom_e]),
                        np.concatenate([northing, bottom_n]),
                    ]
                )
            )
        first = int(np.argmin(points["TINIT"]))
        hypocentre = np.array(
            to_map.transform(points["LON"][first], points["LAT"][first])
        )
        slip = None
        if rates is not None:
            shapes = [(int(plane["NDIP"]), int(plane["NSTK"])) for plane in planes]
            slip = Slip.from_points(points, rates, shapes, crs)
        return cls(segments, hypocentre, float(points["TINIT"].max()), outlines, slip)


@dataclasses.dataclass
class Scene:
    """Static geometry and textures, prepared once and shared with workers."""

    mesh_easting: npt.NDArray[np.float64]
    """Map easting of close-up mesh nodes, `(i, j)` along SW4's axes, over the
    simulated domain only."""
    mesh_northing: npt.NDArray[np.float64]
    """Map northing of close-up mesh nodes."""
    mesh_elevation: npt.NDArray[np.float32]
    """Ground elevation (m) at close-up mesh nodes (0 on the sea)."""
    mesh_texture_uv: npt.NDArray[np.float64]
    """Texture coordinates of close-up mesh nodes, `(i, j, 2)`."""
    mesh_index: tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]
    """SW4 image indices `(i, j)` of close-up mesh nodes."""
    terrain_texture: npt.NDArray[np.uint8]
    """Terrain colours on the SW4 grid, `(rows, columns, 3)`."""
    context_bounds: tuple[float, float, float, float]
    """Map bounds of the flat context map."""
    context_texture: npt.NDArray[np.uint8]
    """Flat context map, north up, `(rows, columns, 3)`."""
    wave_stride: int
    """Stride from SW4 image points to shaking texture pixels."""
    wave_opacity: npt.NDArray[np.float32]
    """Opacity multiplier for the shaking texture: faint at sea, none outside
    the domain."""
    wave_easting: npt.NDArray[np.float64]
    """Map easting of shaking texture pixels."""
    wave_northing: npt.NDArray[np.float64]
    """Map northing of shaking texture pixels."""
    wave_inside: npt.NDArray[np.bool_]
    """Whether each shaking texture pixel is inside the simulated domain."""
    height_bounds: tuple[float, float, float, float]
    """Map bounds of `height`."""
    height: npt.NDArray[np.float32]
    """Ground elevation (m) on a regular north-up map grid, for draping
    labels and lines and testing what the terrain hides."""
    domain: npt.NDArray[np.float64]
    """Map corners of the simulated domain (inside SW4's sponge), `(4, 2)`."""
    inset_land: list[npt.NDArray[np.float64]]
    """Simplified outlines of the region's land, for the inset map."""
    inset_bounds: tuple[float, float, float, float]
    """Map bounds of the inset map."""
    credits: str
    """The data credits shown on the final map."""
    towns: list[Town]
    """Towns on the SW4 grid or not far outside it."""
    rupture: Rupture
    """The rupture."""
    title: str
    """The movie's title, e.g. "Thursday 26th March Mw 6.3 earthquake"."""
    location: str
    """Where the epicentre is, in words."""
    is_real: bool
    """Whether this is an earthquake that happened, rather than a scenario."""

    def height_at(
        self, easting: npt.ArrayLike, northing: npt.ArrayLike
    ) -> npt.NDArray[np.float32]:
        """Look up ground elevation, bilinearly.

        Parameters
        ----------
        easting : array-like
            Map easting (m).
        northing : array-like
            Map northing (m).

        Returns
        -------
        np.ndarray
            Elevation (m); 0 off the grid.
        """
        min_e, min_n, max_e, max_n = self.height_bounds
        rows, columns = self.height.shape
        column = (np.asarray(easting) - min_e) / (max_e - min_e) * (columns - 1)
        row = (max_n - np.asarray(northing)) / (max_n - min_n) * (rows - 1)
        return ndimage.map_coordinates(
            self.height, [np.atleast_1d(row), np.atleast_1d(column)], order=1, cval=0.0
        ).reshape(np.shape(easting))


def _stride(size: int, spacing: float, target: float, max_pixels: int) -> int:
    """Pick an integer stride that meets a spacing and a pixel budget."""
    return max(1, round(target / spacing), int(np.ceil(size / max_pixels)))


def build_scene(
    geometry: GridGeometry,
    topo: npt.NDArray[np.float32],
    spacing: float,
    domain: npt.NDArray[np.float64],
    coastline: shapely.Geometry,
    surroundings: shapely.Geometry,
    water: shapely.Geometry,
    roads: shapely.Geometry,
    towns: list[Town],
    region: Region,
    rupture: Rupture,
    title: str,
    location: str,
    is_real: bool,
) -> Scene:
    """Prepare the terrain, map and labels for a movie.

    Parameters
    ----------
    geometry : GridGeometry
        Where SW4's grid sits.
    topo : np.ndarray
        SW4's `topo` image (m, positive up), `(ni, nj)`.
    spacing : float
        SW4 image spacing (m).
    domain : np.ndarray
        Map corners of the simulated domain, `(4, 2)`.
    coastline : shapely.Geometry
        Land polygons in map coordinates, for SW4's grid.
    surroundings : shapely.Geometry
        Land polygons in map coordinates, for the flat map around the grid and
        the inset. The same as `coastline` unless that is cut off not far out.
    water : shapely.Geometry
        Lake and river polygons in map coordinates.
    roads : shapely.Geometry
        Road centrelines in map coordinates.
    towns : list[Town]
        The region's towns, largest first.
    region : Region
        The part of the world the simulation is in.
    rupture : Rupture
        The rupture.
    title : str
        The movie's title.
    location : str
        Where the epicentre is, in words.
    is_real : bool
        Whether this is an earthquake that happened.

    Returns
    -------
    Scene
        The prepared scene.

    Raises
    ------
    ValueError
        If the domain isn't in SW4's grid, or there is no land anywhere near it.
    """
    ni, nj = topo.shape
    topo = np.nan_to_num(topo, nan=0.0)

    def _grid_pixels(stride: int) -> PixelMap:
        """Take map coordinates to pixels of the SW4 grid sampled every `stride` points."""

        # Raster rows run along SW4's x axis and columns along its y axis.
        def _to_pixels(
            easting: npt.NDArray[np.float64], northing: npt.NDArray[np.float64]
        ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
            """Take map coordinates to (column, row) pixels of the strided grid."""
            x, y = geometry.from_map(easting, northing)
            return y / (spacing * stride), x / (spacing * stride)

        return _to_pixels

    corners_i = np.array([0, ni - 1, ni - 1, 0]) * spacing
    corners_j = np.array([0, 0, nj - 1, nj - 1]) * spacing
    corner_e, corner_n = geometry.to_map(corners_i, corners_j)
    grid_bounds = (
        float(corner_e.min()) - 2e3,
        float(corner_n.min()) - 2e3,
        float(corner_e.max()) + 2e3,
        float(corner_n.max()) + 2e3,
    )

    # Inside the domain: a rectangle in SW4's own coordinates.
    domain_x, domain_y = geometry.from_map(domain[:, 0], domain[:, 1])
    if not (
        0 < domain_x.mean() < (ni - 1) * spacing
        and 0 < domain_y.mean() < (nj - 1) * spacing
    ):
        raise ValueError(
            "The realisation's domain is not where SW4's grid is: they are from"
            " different runs."
        )

    def _inside_domain(
        i: npt.NDArray[np.float64], j: npt.NDArray[np.float64]
    ) -> npt.NDArray[np.bool_]:
        """Whether SW4 image points `(i, j)` lie inside the simulated domain."""
        x, y = i * spacing, j * spacing
        # An edge on a grid point is inside, whichever way projecting it rounds.
        edge = 1e-3
        return (
            (x >= domain_x.min() - edge)
            & (x <= domain_x.max() + edge)
            & (y >= domain_y.min() - edge)
            & (y <= domain_y.max() + edge)
        )

    # Terrain texture on SW4's grid.
    t = _stride(max(ni, nj), spacing, spacing, TEXTURE_MAX_PIXELS)
    elevation = topo[::t, ::t]
    land = coverage(coastline, grid_bounds, _grid_pixels(t), elevation.shape)
    lake = coverage(water, grid_bounds, _grid_pixels(t), elevation.shape)
    ground = np.where(land > 0.5, np.maximum(elevation, 0.0), 0.0).astype(np.float32)
    shade = hillshade(elevation, spacing * t, geometry.azimuth)
    rgb = tint(elevation, land, lake, shade, spacing * t, region.land_stops)
    road = land * line_coverage(
        roads,
        grid_bounds,
        _grid_pixels(t),
        elevation.shape,
        max(1.0, ROAD_WIDTH / (spacing * t)),
    )
    road = (road * palette.ROAD_OPACITY)[..., None]
    rgb = rgb * (1 - road) + hex_rgb(palette.ROAD) * road
    ti, tj = np.meshgrid(
        np.arange(elevation.shape[0]) * t,
        np.arange(elevation.shape[1]) * t,
        indexing="ij",
    )
    rgb = dim(rgb, (~_inside_domain(ti, tj)).astype(np.float32))
    terrain_texture = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)

    # Close-up mesh, over the simulated domain only: SW4's absorbing layer
    # around it shows the flat context map beneath, like everything outside.
    m = _stride(max(ni, nj), spacing, MESH_SPACING, 10**9)
    mi = np.arange(0, ni, m)
    mj = np.arange(0, nj, m)
    mi = mi[_inside_domain(mi, np.full_like(mi, nj // 2))]
    mj = mj[_inside_domain(np.full_like(mj, ni // 2), mj)]
    mesh_i, mesh_j = np.meshgrid(mi, mj, indexing="ij")
    mesh_easting, mesh_northing = geometry.to_map(mesh_i * spacing, mesh_j * spacing)
    mesh_elevation = ndimage.map_coordinates(
        ndimage.uniform_filter(ground, max(1, m // t)),
        [mesh_i / t, mesh_j / t],
        order=1,
    ).astype(np.float32)
    rows, columns = terrain_texture.shape[:2]
    mesh_texture_uv = np.stack(
        [(mesh_j / t + 0.5) / columns, 1.0 - (mesh_i / t + 0.5) / rows], axis=-1
    )

    # Shaking texture: opacity for sea and sponge.
    w = _stride(max(ni, nj), spacing, spacing, WAVE_MAX_PIXELS)
    wi, wj = np.meshgrid(np.arange(0, ni, w), np.arange(0, nj, w), indexing="ij")
    wave_land = ndimage.map_coordinates(land, [wi / t, wj / t], order=1)
    wave_inside = _inside_domain(wi, wj)
    wave_opacity = (
        np.where(wave_land > 0.5, 1.0, palette.SEA_SHAKING_OPACITY) * wave_inside
    ).astype(np.float32)
    wave_easting, wave_northing = geometry.to_map(wi * spacing, wj * spacing)

    # Flat context map, north up.
    min_e, min_n, max_e, max_n = grid_bounds
    context_bounds = (
        min_e - region.context_pad,
        min_n - region.context_pad,
        max_e + region.context_pad,
        max_n + region.context_pad,
    )
    columns = int((context_bounds[2] - context_bounds[0]) / CONTEXT_RESOLUTION)
    rows = int((context_bounds[3] - context_bounds[1]) / CONTEXT_RESOLUTION)

    def _context_pixels(
        easting: npt.NDArray[np.float64], northing: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """Take map coordinates to (column, row) pixels of the context map."""
        return (
            (easting - context_bounds[0]) / CONTEXT_RESOLUTION - 0.5,
            (context_bounds[3] - northing) / CONTEXT_RESOLUTION - 0.5,
        )

    context_land = coverage(
        surroundings, context_bounds, _context_pixels, (rows, columns)
    )
    # A coastline for elsewhere, or in another CRS, would draw as open sea.
    for polygons in (coastline, surroundings):
        if not shapely.intersects(polygons, shapely.box(*context_bounds)):
            raise ValueError(
                f"The coastline has no land within {region.context_pad / 1e3:.0f} km of SW4's"
                f" grid: it is for another place, or not in {geometry.crs}."
            )
    context_lake = coverage(water, context_bounds, _context_pixels, (rows, columns))
    context_rgb = tint(
        np.zeros((rows, columns), np.float32),
        context_land,
        context_lake,
        None,
        CONTEXT_RESOLUTION,
        region.land_stops,
    )
    context_texture = (
        np.clip(dim(context_rgb, np.ones((rows, columns), np.float32)), 0, 1) * 255
    ).astype(np.uint8)

    # Elevation on a regular map grid, for draping and occlusion.
    ce = context_bounds[0] + (np.arange(columns) + 0.5) * CONTEXT_RESOLUTION
    cn = context_bounds[3] - (np.arange(rows) + 0.5) * CONTEXT_RESOLUTION
    context_e, context_n = np.meshgrid(ce, cn)
    gx, gy = geometry.from_map(context_e, context_n)
    height = np.where(
        _inside_domain(gx / spacing, gy / spacing),
        ndimage.map_coordinates(
            ground, [gx / (spacing * t), gy / (spacing * t)], order=1, cval=0.0
        ),
        0.0,
    ).astype(np.float32)
    height_bounds = (float(ce[0]), float(cn[-1]), float(ce[-1]), float(cn[0]))

    nearby = [
        town
        for town in towns
        if min_e - TOWN_PAD <= town.easting <= max_e + TOWN_PAD
        and min_n - TOWN_PAD <= town.northing <= max_n + TOWN_PAD
    ]
    inset_bounds = region.inset_bounds_in(geometry.crs)
    return Scene(
        mesh_easting=mesh_easting,
        mesh_northing=mesh_northing,
        mesh_elevation=mesh_elevation,
        mesh_texture_uv=mesh_texture_uv,
        mesh_index=(mesh_i, mesh_j),
        terrain_texture=terrain_texture,
        context_bounds=context_bounds,
        context_texture=context_texture,
        wave_stride=w,
        wave_opacity=wave_opacity,
        wave_easting=wave_easting,
        wave_northing=wave_northing,
        wave_inside=wave_inside,
        height_bounds=height_bounds,
        height=height,
        domain=domain,
        inset_land=inset_outline(surroundings, inset_bounds),
        inset_bounds=inset_bounds,
        credits=region.credits,
        towns=nearby,
        rupture=rupture,
        title=title,
        location=location,
        is_real=is_real,
    )
