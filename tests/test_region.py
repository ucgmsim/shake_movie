"""Tests for choosing the part of the world and the projection a movie is drawn
in."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import shapely
from pyproj import Transformer

from shake_movie import scene
from shake_movie.realisation import Realisation
from shake_movie.region import (
    NEW_ZEALAND,
    NZTM,
    REGIONS,
    Region,
    check_crs,
    find_region,
)

UTM_19S = "EPSG:32719"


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
