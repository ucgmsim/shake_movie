"""The parts of the world the movie has map data for.

A `Region` holds what differs between them: towns, lakes, rivers, roads and
coastline, the inset map, land colours, time zone and credits. It is chosen by
where the simulated domain is. The projection the movie is drawn in is not the
region's but the realisation's own `domain.crs`.

To add a region, vendor its map files in one projected CRS, with their source
and licence in the docstrings here and in the README, and list it in `REGIONS`.
"""

import dataclasses
from zoneinfo import ZoneInfo

from pyproj import CRS, Proj, Transformer

from shake_movie import palette

NZTM = "EPSG:2193"
"""New Zealand Transverse Mercator: the projection of New Zealand's map files,
and of realisations that don't name one."""

MAX_SCALE_ERROR = 0.02
"""How far a projection may stretch distances in the domain. NZTM and UTM stay
under this across their countries; used on another one, they don't."""


@dataclasses.dataclass(frozen=True)
class Region:
    """A part of the world, and what the movie draws there."""

    name: str
    """What the region is called in messages."""
    bounds: tuple[float, float, float, float]
    """Degrees `(west, south, east, north)` the region covers; `east` passes
    180 where the region crosses the antimeridian."""
    crs: str
    """The projection of the map files and `inset_bounds`."""
    time_zone: ZoneInfo
    """Earthquakes are dated in this time zone."""
    places: str
    """The vendored town list: name, population, latitude and longitude."""
    water: tuple[str, ...]
    """The vendored lakes and wide rivers, as gzipped WKB polygons."""
    roads: str
    """The vendored main roads, as gzipped WKB lines."""
    coastline: str | None
    """The vendored coastline, as gzipped WKB polygons, drawn beyond the
    domain. None where the velocity model's coastline covers the whole region,
    with LINZ's downloaded to stand in for it."""
    inset_bounds: tuple[float, float, float, float]
    """Bounds `(min_e, min_n, max_e, max_n)` of the inset map, in `crs`."""
    land_stops: tuple[tuple[float, str], ...]
    """Land colour by elevation (m), up to the region's highest ground."""
    credits: str
    """The data credits shown on the final map."""
    context_pad: float = 200e3
    """How much flat map is drawn around the SW4 grid (m)."""
    has_geonet: bool = False
    """Whether realisations may be named by GeoNet public IDs."""

    def contains(self, longitude: float, latitude: float) -> bool:
        """Whether a point is in the region.

        Parameters
        ----------
        longitude : float
            Longitude.
        latitude : float
            Latitude.

        Returns
        -------
        bool
            True inside `bounds`.
        """
        west, south, east, north = self.bounds
        return (longitude - west) % 360 <= east - west and south <= latitude <= north

    def inset_bounds_in(self, crs: str) -> tuple[float, float, float, float]:
        """The inset map's bounds in the movie's projection.

        Parameters
        ----------
        crs : str
            The movie's projection.

        Returns
        -------
        tuple[float, float, float, float]
            Bounds `(min_e, min_n, max_e, max_n)`.
        """
        if same_crs(self.crs, crs):
            return self.inset_bounds
        return Transformer.from_crs(self.crs, crs, always_xy=True).transform_bounds(
            *self.inset_bounds
        )


NEW_ZEALAND = Region(
    name="New Zealand",
    bounds=(160.0, -56.0, 190.0, -26.0),
    crs=NZTM,
    time_zone=ZoneInfo("Pacific/Auckland"),
    places="nz_places.csv",
    water=("nz_lakes.wkb.gz", "nz_rivers.wkb.gz"),
    roads="nz_highways.wkb.gz",
    coastline=None,
    # The North, South and Stewart Islands, leaving out the Chathams and
    # sub-Antarctic islands.
    inset_bounds=(1_050_000.0, 4_730_000.0, 2_110_000.0, 6_210_000.0),
    land_stops=palette.LAND_STOPS,
    credits="Simulated with SW4  ·  Coastline: LINZ (CC BY)  ·  Places © OpenStreetMap contributors",
    has_geonet=True,
)
"""New Zealand. All in NZTM, as gzipped WKB:

- Lakes: LINZ's NZ Lake Polygons (Topo 1:50k), CC BY 4.0, with lakes under
  0.25 km^2 dropped and outlines simplified to 20 m. Rebuilt from the LDS
  shapefile with `ogr2ogr -dialect SQLite -sql 'SELECT
  ST_SimplifyPreserveTopology(geometry, 20) FROM "nz-lake-polygons-topo-150k"
  WHERE ST_Area(geometry) >= 250000'`.
- Rivers: LINZ's NZ River Polygons (Topo 1:50k), CC BY 4.0, the wide rivers
  mapped as areas, such as Canterbury's braided riverbeds. Simplified to 20 m
  with `ogr2ogr`, then unioned, pieces under 0.1 km^2 dropped and simplified to
  30 m.
- Roads: the state highways (`hway_num` set) of LINZ's NZ Road Centrelines
  (Topo 1:50k), CC BY 4.0, simplified to 20 m and merged into lines.

The towns are OpenStreetMap's (see the file's header)."""

CHILE = Region(
    name="Chile",
    bounds=(-79.5, -58.0, -62.0, -15.0),
    crs="EPSG:32719",
    time_zone=ZoneInfo("America/Santiago"),
    places="chile_places.csv",
    water=("chile_lakes.wkb.gz",),
    roads="chile_highways.wkb.gz",
    coastline="chile_coastline.wkb.gz",
    # The mainland, from Arica to Cape Horn.
    inset_bounds=(-250_000.0, 3_750_000.0, 1_150_000.0, 8_100_000.0),
    land_stops=palette.ANDES_STOPS,
    # OpenStreetMap for the epicentre's place, from Nominatim.
    credits="Simulated with SW4  ·  USGS  ·  HydroLAKES, GeoNames (CC BY)  ·  © OpenStreetMap contributors",
    # Wide enough for the final map of a domain twice as long as it is wide. The
    # land to the east would otherwise end in view, in what looks like a coast.
    context_pad=500e3,
)
"""Chile and the country around it. All in UTM zone 19S, as gzipped WKB on a
10 m grid, and cut to `bounds`:

- Coastline: the mainland and the islands over 2 km^2 of USGS's Global Islands
  (https://doi.org/10.5066/P91ZCSGM), public domain, simplified to 200 m.
- Lakes: the lakes and reservoirs over 1 km^2 of HydroLAKES 1.0 (Messager et
  al., 2016, https://www.hydrosheds.org/products/hydrolakes), CC BY 4.0,
  simplified to 100 m.
- Roads: Natural Earth's 1:10m roads (`type` Major Highway or Road), public
  domain, simplified to 50 m. They are generalised: up to a few km out.

The towns are GeoNames' (see the file's header). There are no rivers: the open
data has centrelines, not the areas drawn for New Zealand's."""

REGIONS = (NEW_ZEALAND, CHILE)
"""Every region, in the order they are looked up."""


def find_region(longitude: float, latitude: float) -> Region:
    """Find the region a point is in.

    Parameters
    ----------
    longitude : float
        Longitude.
    latitude : float
        Latitude.

    Returns
    -------
    Region
        The region.

    Raises
    ------
    ValueError
        If the point is in none of them.
    """
    for region in REGIONS:
        if region.contains(longitude, latitude):
            return region
    names = ", ".join(region.name for region in REGIONS)
    raise ValueError(
        f"There is no map data for the domain, around {latitude:.2f},"
        f" {longitude:.2f}: shake_movie has {names}. See shake_movie/region.py"
        " to add a region."
    )


def same_crs(first: str, second: str) -> bool:
    """Whether two names are of the same CRS.

    Parameters
    ----------
    first : str
        A CRS, as PROJ reads it.
    second : str
        Another.

    Returns
    -------
    bool
        True if their coordinates are interchangeable.
    """
    return first == second or CRS.from_user_input(first) == CRS.from_user_input(second)


def check_crs(crs: str, longitude: float, latitude: float) -> None:
    """Check that a map of the domain can be drawn in a projection.

    Parameters
    ----------
    crs : str
        The projection.
    longitude : float
        Longitude of the domain's centre.
    latitude : float
        Latitude of the domain's centre.

    Raises
    ------
    ValueError
        If it isn't a projection in metres, or distorts distances in the
        domain, as another country's does.
    """
    parsed = CRS.from_user_input(crs)
    if not parsed.is_projected or any(
        axis.unit_conversion_factor != 1.0 for axis in parsed.axis_info
    ):
        raise ValueError(
            f"The domain's CRS, {crs} ({parsed.name}), is not a projection in metres."
        )
    factors = Proj(parsed).get_factors(longitude, latitude)
    scales = factors.meridional_scale, factors.parallel_scale
    # Far from a projection's own part of the world the factors are infinite.
    if not all(abs(scale - 1.0) <= MAX_SCALE_ERROR for scale in scales):
        raise ValueError(
            f"The domain's CRS, {crs} ({parsed.name}), is for another part of the"
            f" world: at {latitude:.2f}, {longitude:.2f} it scales distances by"
            f" {max(scales):.3g}."
        )
