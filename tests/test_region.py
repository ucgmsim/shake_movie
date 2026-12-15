"""Tests for choosing the part of the world and the projection a movie is drawn
in, and for a run outside New Zealand from its files to its scene."""

import dataclasses
import datetime
import gzip
import json
from pathlib import Path

import numpy as np
import pytest
import shapely
from conftest import CHILE_GRID, write_run
from pyproj import Geod, Transformer

from shake_movie import camera, cli, render, scene
from shake_movie.realisation import Realisation
from shake_movie.region import (
    CHILE,
    NEW_ZEALAND,
    NZTM,
    REGIONS,
    Region,
    check_crs,
    find_region,
)

UTM_19S = "EPSG:32719"
SETTINGS = render.Settings(width=640, height=360, fps=4)
VALPARAISO = (-71.6296, -33.0360)
"""Longitude and latitude."""


def _plan(run: dict[str, Path], coastline: Path | None = None) -> cli.MoviePlan:
    """Plan a run's movie, offline."""
    return cli.plan_movie(
        run["sw4_input"],
        run["realisation"],
        SETTINGS,
        coastline=coastline,
        online=False,
    )


def _edit_domain(path: Path, **changes: object) -> None:
    """Change the domain section of a realisation, dropping keys set to None."""
    config = json.loads(path.read_text())
    config["domain"] |= changes
    config["domain"] = {k: v for k, v in config["domain"].items() if v is not None}
    path.write_text(json.dumps(config))


@pytest.mark.parametrize(
    ("longitude", "latitude", "region"),
    [
        (174.8, -41.3, NEW_ZEALAND),
        (-176.5, -44.0, NEW_ZEALAND),  # the Chathams, over the antimeridian
        (-71.9, -32.8, CHILE),
        (-70.0, -54.0, CHILE),
    ],
)
def test_find_region(longitude: float, latitude: float, region: Region) -> None:
    """A region is found by where the domain is, on both sides of 180."""
    assert find_region(longitude, latitude) is region


@pytest.mark.parametrize("point", [(151.2, -33.9), (139.7, 35.7), (-99.1, 19.4)])
def test_unknown_places_are_rejected(point: tuple[float, float]) -> None:
    """Somewhere without map data is an error, not a map of open sea."""
    with pytest.raises(ValueError, match="no map data for the domain"):
        find_region(*point)


@pytest.mark.parametrize(
    ("crs", "point"),
    [
        (NZTM, (174.8, -41.3)),
        (NZTM, (-176.5, -44.0)),
        (UTM_19S, (-71.9, -32.8)),
        ("EPSG:32718", (-72.5, -38.0)),
    ],
)
def test_suitable_projections_pass(crs: str, point: tuple[float, float]) -> None:
    """A country's own projection is fine all over it."""
    check_crs(crs, *point)


@pytest.mark.parametrize(
    ("crs", "point", "message"),
    [
        (NZTM, (-71.9, -32.8), "another part of the world"),
        (UTM_19S, (172.5, -43.5), "another part of the world"),
        ("EPSG:4326", (-71.9, -32.8), "not a projection in metres"),
        ("EPSG:2227", (-122.0, 37.5), "not a projection in metres"),  # US feet
    ],
)
def test_unsuitable_projections_are_rejected(
    crs: str, point: tuple[float, float], message: str
) -> None:
    """Another country's projection, or degrees or feet, is an error."""
    with pytest.raises(ValueError, match=message):
        check_crs(crs, *point)


@pytest.mark.parametrize("region", REGIONS, ids=lambda region: region.name)
def test_regions_map_data_is_where_the_region_is(region: Region) -> None:
    """Each region's vendored files load inside its bounds, its biggest town is by
    a main road, and the inset map has it."""
    to_degrees = Transformer.from_crs(region.crs, "EPSG:4326", always_xy=True)
    towns = scene.load_towns(region, region.crs)
    assert len(towns) > 500
    places = np.array([(town.easting, town.northing) for town in towns])
    water = scene.load_water(region, region.crs)
    roads = scene.load_roads(region, region.crs)
    assert water.is_valid
    # Files cut to the bounds and rounded to 10 m may end just past them.
    west, south, east, north = region.bounds
    wider = dataclasses.replace(
        region, bounds=(west - 0.01, south - 0.01, east + 0.01, north + 0.01)
    )
    points = np.vstack(
        [
            places,
            shapely.get_coordinates(water)[::500],
            shapely.get_coordinates(roads)[::100],
        ]
    )
    assert all(wider.contains(*to_degrees.transform(x, y)) for x, y in points)
    assert roads.distance(shapely.Point(places[0])) < 5e3
    assert shapely.box(*region.inset_bounds).contains(shapely.Point(places[0]))
    assert region.land_stops[0][0] == 0.0


def test_region_data_follows_the_movies_projection() -> None:
    """In another zone, the map files move with it: the biggest lake and the
    inset map stay over the same ground."""
    other = "EPSG:32718"
    here, there = (scene.load_water(CHILE, crs) for crs in (CHILE.crs, other))
    moved = Transformer.from_crs(CHILE.crs, other, always_xy=True)
    lake = max(shapely.get_parts(here), key=shapely.area).representative_point()
    assert there.contains(shapely.Point(*moved.transform(lake.x, lake.y)))
    box = CHILE.inset_bounds_in(other)
    x, y = moved.transform(*np.reshape(CHILE.inset_bounds, (2, 2)).mean(axis=0))
    assert box[0] < x < box[2] and box[1] < y < box[3]
    assert CHILE.inset_bounds_in(CHILE.crs) == CHILE.inset_bounds


def test_chilean_run_is_drawn_in_its_own_projection(
    chile_run: dict[str, Path],
) -> None:
    """A run by Valparaíso, whose realisation is in UTM 19S, is mapped there:
    true distances, real towns where they belong, and land under them. In NZTM
    everything is 1.5 times too long and the rest of the checks fail too."""
    plan = _plan(chile_run)
    built = plan.scene
    assert plan.realisation.region is CHILE and plan.realisation.crs == UTM_19S

    # The map's distances are the ground's.
    east, north = built.wave_easting, built.wave_northing
    to_degrees = Transformer.from_crs(UTM_19S, "EPSG:4326", always_xy=True)
    (lon0, lon1), (lat0, lat1) = to_degrees.transform(
        [east[0, 0], east[-1, -1]], [north[0, 0], north[-1, -1]]
    )
    _, _, ground = Geod(ellps="WGS84").inv(lon0, lat0, lon1, lat1)
    drawn = np.hypot(east[-1, -1] - east[0, 0], north[-1, -1] - north[0, 0])
    assert drawn == pytest.approx(ground, rel=2e-3)
    assert ground == pytest.approx(np.hypot(40e3, 50e3), rel=2e-3)
    assert lat0 == pytest.approx(CHILE_GRID["lat"], abs=1e-4)
    assert lon0 == pytest.approx(CHILE_GRID["lon"], abs=1e-4)

    # Towns are Chile's, at their own UTM coordinates, inside the domain.
    valparaiso = next(town for town in built.towns if town.name == "Valparaíso")
    to_utm = Transformer.from_crs("EPSG:4326", UTM_19S, always_xy=True)
    expected = to_utm.transform(*VALPARAISO)
    assert (
        np.hypot(valparaiso.easting - expected[0], valparaiso.northing - expected[1])
        < 500
    )
    assert shapely.Polygon(built.domain).contains(shapely.Point(*expected))
    assert (built.wave_opacity == 1.0).any()

    # The flat map around is mostly Chile's own coast: land east, sea west.
    middle = built.context_texture[built.context_texture.shape[0] // 2].astype(int)
    assert middle[5, 2] > middle[5, 0] and middle[-5, 2] < middle[-5, 1]
    assert built.credits == CHILE.credits and built.inset_land


def test_chiles_map_fills_the_final_frame() -> None:
    """The flat map reaches the sides of a 16:9 frame around a domain nearly twice
    as long as it is wide, so the land doesn't end in view like a coast."""
    domain = np.array([[0, 0], [2.4e5, 0], [2.4e5, 4.35e5], [0, 4.35e5]])
    shot = camera.map_shot(domain, 16 / 9)
    half = shot.distance * np.tan(np.radians(camera.VERTICAL_FOV / 2)) * 16 / 9
    assert 1.2e5 + NEW_ZEALAND.context_pad < half < 1.2e5 + CHILE.context_pad


def test_chilean_run_is_dated_in_chile(chile_run: dict[str, Path]) -> None:
    """The realisation's event time, 03:44 UTC, was the evening before there."""
    plan = _plan(chile_run)
    assert plan.naming.title == "Sunday 7th August Mw 6.0 earthquake"
    assert plan.metadata()["time"] == "2022-08-07T23:44:55-04:00"
    assert plan.naming.is_real


def test_chilean_run_without_a_time_has_no_date(chile_run: dict[str, Path]) -> None:
    """A null event time, as realisations have by default, only drops the date."""
    config = json.loads(chile_run["realisation"].read_text())
    config["metadata"]["event_time"] = None
    chile_run["realisation"].write_text(json.dumps(config))
    plan = _plan(chile_run)
    assert plan.naming.title == "Mw 6.0 earthquake"
    assert plan.metadata()["time"] is None


def test_missing_crs_outside_new_zealand_is_an_error(
    chile_run: dict[str, Path],
) -> None:
    """Realisations without a CRS are only taken as NZTM in New Zealand."""
    _edit_domain(chile_run["realisation"], crs=None)
    with pytest.raises(ValueError, match="no domain.crs"):
        Realisation.read(chile_run["realisation"])


def test_realisation_without_a_crs_is_in_nztm(sw4_run: dict[str, Path]) -> None:
    """New Zealand's realisations from before there was a CRS read as NZTM."""
    info = Realisation.read(sw4_run["realisation"])
    assert info.crs == NZTM and info.region is NEW_ZEALAND
    assert info.event_time is None
    _edit_domain(sw4_run["realisation"], crs=NZTM)
    named = Realisation.read(sw4_run["realisation"])
    np.testing.assert_array_equal(named.domain, info.domain)


def test_domain_over_the_antimeridian_is_in_new_zealand(
    sw4_run: dict[str, Path],
) -> None:
    """Corners at 179 and -179 degrees are 2 degrees apart, not 358."""
    corners = [(-37, 179), (-37, -179), (-39, -179), (-39, 179)]
    domain = [{"latitude": lat, "longitude": lon} for lat, lon in corners]
    _edit_domain(sw4_run["realisation"], domain=domain)
    info = Realisation.read(sw4_run["realisation"])
    assert info.region is NEW_ZEALAND
    assert 1.6e5 < np.ptp(info.domain[:, 0]) < 2.2e5


def test_wrong_crs_is_an_error(chile_run: dict[str, Path]) -> None:
    """A Chilean domain in NZTM stops the movie."""
    _edit_domain(chile_run["realisation"], crs=NZTM)
    with pytest.raises(ValueError, match="another part of the world"):
        _plan(chile_run)


def test_event_time_needs_an_offset(chile_run: dict[str, Path]) -> None:
    """A time that could be anyone's is an error, as it is in the workflow."""
    config = json.loads(chile_run["realisation"].read_text())
    config["metadata"]["event_time"] = "2022-08-08T03:44:55"
    chile_run["realisation"].write_text(json.dumps(config))
    with pytest.raises(ValueError, match="no UTC offset"):
        Realisation.read(chile_run["realisation"])


def test_event_time_is_read(chile_run: dict[str, Path]) -> None:
    """The event time is an instant."""
    info = Realisation.read(chile_run["realisation"])
    assert info.event_time == datetime.datetime(
        2022, 8, 8, 3, 44, 55, tzinfo=datetime.UTC
    )


def test_chile_never_gets_linzs_coastline(
    chile_run: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the velocity model's, Chile's own coastline is used: nothing is
    downloaded, and the land is there."""

    def _no_download() -> Path:
        """Fail: LINZ's coastline has no Chile in it."""
        raise AssertionError("downloaded LINZ's coastline")

    monkeypatch.setattr(scene, "download_coastline", _no_download)
    chile_run["coastline"].unlink()
    plan = _plan(chile_run)
    valparaiso = next(t for t in plan.scene.towns if t.name == "Valparaíso")
    distance = np.hypot(
        plan.scene.wave_easting - valparaiso.easting - 5e3,
        plan.scene.wave_northing - valparaiso.northing,
    )
    nearest = np.unravel_index(distance.argmin(), distance.shape)
    assert distance[nearest] < 1.5e3
    assert plan.scene.wave_opacity[nearest] == 1.0


@pytest.mark.parametrize("suffix", [".gmt", ".wkb.gz"])
def test_coastline_for_elsewhere_is_an_error(
    tmp_path: Path, chile_run: dict[str, Path], suffix: str
) -> None:
    """A coastline with no land near the domain would draw as open sea."""
    path = tmp_path / f"nz{suffix}"
    corners = [(172, -44), (173, -44), (173, -43), (172, -43), (172, -44)]
    if suffix == ".gmt":
        path.write_text("\n".join([">", *(f"{x} {y}" for x, y in corners)]))
    else:
        land = shapely.box(1_500_000, 5_100_000, 1_600_000, 5_200_000)
        path.write_bytes(gzip.compress(shapely.to_wkb(land)))
    with pytest.raises(ValueError, match="coastline has no land"):
        _plan(chile_run, coastline=path)


def test_wkb_coastline_is_reprojected_from_its_srid() -> None:
    """nzcvm's coastlines name their CRS, so they needn't be in the map's."""
    other = scene.load_coastline(scene.region_coastline(CHILE), "EPSG:32718")
    to_map = Transformer.from_crs("EPSG:4326", "EPSG:32718", always_xy=True)
    assert other.contains(shapely.Point(*to_map.transform(-70.65, -33.45)))
    assert not other.contains(shapely.Point(*to_map.transform(-73.5, -33.45)))


def test_grid_and_realisation_must_be_of_one_run(
    tmp_path: Path, chile_run: dict[str, Path]
) -> None:
    """A realisation from another run, 200 km north, is an error."""
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    other = write_run(
        elsewhere, CHILE_GRID | {"lat": -31.4}, UTM_19S, domain_crs=UTM_19S
    )
    with pytest.raises(ValueError, match="different runs"):
        _plan(chile_run | {"realisation": other["realisation"]})
