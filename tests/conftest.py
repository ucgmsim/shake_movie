"""Shared fixtures: a small SW4 run built around SW4's own output files."""

import shutil
from collections.abc import Callable
from pathlib import Path

import fake_sw4
import numpy as np
import numpy.typing as npt
import pytest
from pyproj import Transformer

from shake_movie.region import NZTM
from shake_movie.sw4_images import GridGeometry

DATA = Path(__file__).parent / "data" / "sw4_images"
SPACING = 1000.0


@pytest.fixture
def geometry() -> GridGeometry:
    """The geometry of SW4's fixture grid (40 x 50 km, rotated 30 degrees)."""
    return GridGeometry.from_sw4_input(DATA / "input.sw4", NZTM)


def _lon_lat(geometry: GridGeometry, x: float, y: float) -> tuple[float, float]:
    """Longitude and latitude of an SW4 grid point."""
    easting, northing = geometry.to_map(x, y)
    lon, lat = Transformer.from_crs(
        geometry.crs, "EPSG:4326", always_xy=True
    ).transform(easting, northing)
    return float(lon), float(lat)


def write_square_coastline(path: Path, geometry: GridGeometry) -> Path:
    """Write a GMT coastline making the grid's x < 25 km side land."""
    corners = [(-5e3, -5e3), (25e3, -5e3), (25e3, 55e3), (-5e3, 55e3), (-5e3, -5e3)]
    lines = ["# test coastline", ">"]
    lines += [
        " ".join(f"{v:.6f}" for v in _lon_lat(geometry, x, y)) for x, y in corners
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


SPONGE = 6e3
"""Width of the fake absorbing layer at the edge of the fixture grid (m)."""


def write_measures(
    path: Path,
    geometry: GridGeometry,
    pgv_at: Callable[[npt.NDArray[np.float64], npt.NDArray[np.float64]], npt.NDArray],
) -> Path:
    """Write broadband PGV (cm/s) at stations every 2 km over the fixture grid.

    `pgv_at` gives PGV from SW4 grid coordinates. Stations within `SPONGE` of
    the grid's edge are marked as inside SW4's absorbing layer and given an
    absurd PGV, so using them would show.
    """
    x, y = (
        values.ravel()
        for values in np.meshgrid(
            np.arange(0.0, 40.1e3, 2e3), np.arange(0.0, 50.1e3, 2e3), indexing="ij"
        )
    )
    lon, lat = np.transpose(
        [_lon_lat(geometry, a, b) for a, b in zip(x, y, strict=True)]
    )
    sponge = (x < SPONGE) | (x > 40e3 - SPONGE) | (y < SPONGE) | (y > 50e3 - SPONGE)
    pgv = np.where(sponge, 1e4, pgv_at(x, y))
    return fake_sw4.write_intensity_measures(
        path, lat, lon, pgv, np.where(sponge, 5.0, 0.0)
    )


NZ_GRID: dict[str, float | str] = {
    "x": 40000,
    "y": 50000,
    "z": 24000,
    "h": 1000,
    "lat": -43.5,
    "lon": 172.5,
    "az": 30,
    "proj": "tmerc",
    "ellps": "GRS80",
    "lon_p": 173,
    "lat_p": 0,
    "scale": 0.9996,
}
"""The `grid` command SW4's fixture images were written with."""

CHILE_GRID = NZ_GRID | {
    "lat": -33.2,
    "lon": -71.9,
    "az": 0,
    "ellps": "WGS84",
    "lon_p": -69,
}
"""The same grid by Valparaíso, as the workflow writes one for EPSG:32719: its x
axis runs north, so its low x side is the south."""


@pytest.fixture
def sw4_run(tmp_path: Path) -> dict[str, Path]:
    """A complete SW4 run in New Zealand."""
    return write_run(tmp_path, NZ_GRID, NZTM)


@pytest.fixture
def chile_run(tmp_path: Path) -> dict[str, Path]:
    """A complete SW4 run in Chile, whose realisation is in UTM zone 19S."""
    metadata = {"region": "global", "event_time": "2022-08-08T03:44:55+00:00"}
    return write_run(tmp_path, CHILE_GRID, "EPSG:32719", metadata, "EPSG:32719")


def write_run(
    tmp_path: Path,
    grid: dict[str, float | str],
    crs: str,
    metadata: dict[str, object] | None = None,
    domain_crs: str | None = None,
) -> dict[str, Path]:
    """Write a complete SW4 run: SW4's fixture images, an SRF, a realisation and
    an input file pointing at them. `crs` places it on the ground, and
    `domain_crs` is what its realisation says, if anything."""
    geometry = GridGeometry.from_grid_command(
        {key: str(value) for key, value in grid.items()}, crs
    )
    images = tmp_path / "images"
    images.mkdir()
    for path in DATA.glob("*.sw4img.h5"):
        if path.name.split(".")[0] in ("topo", "surf_mag", "surf_hmax"):
            shutil.copy(path, images / path.name)
    # A 10 km fault through the source at (22, 17) km, rupturing from its middle.
    y = np.linspace(12e3, 22e3, 11)
    lon, lat = np.transpose([_lon_lat(geometry, 22e3, value) for value in y])
    depth = np.array([1.0, 5.0])[:, None] * np.ones((1, y.size))
    tinit = np.abs(y - 17e3)[None, :] / 2800.0 + 0.0 * depth
    # Slip peaks mid-fault and shallow, in a 1 s pulse.
    slip = np.array([[2.0], [1.0]]) * (1.5 - np.abs(y - 17e3)[None, :] / 5e3)
    srf = fake_sw4.write_srf(
        tmp_path / "rupture.srf.h5",
        [(np.tile(lon, (2, 1)), np.tile(lat, (2, 1)), depth, tinit)],
        slip=[(slip, np.ones_like(slip))],
    )
    corners = [
        _lon_lat(geometry, x, y)
        for x, y in [(10e3, 10e3), (30e3, 10e3), (30e3, 40e3), (10e3, 40e3)]
    ]
    coastline = write_square_coastline(tmp_path / "coast.gmt", geometry)
    realisation = fake_sw4.write_realisation(
        tmp_path / "realisation.json",
        "test_run",
        {"fault": 6.0},
        [(lat, lon) for lon, lat in corners],
        coastline,
        metadata,
        domain_crs,
    )
    sw4_input = fake_sw4.write_sw4_input(tmp_path / "sw4.in", images, srf, grid)
    return {
        "sw4_input": sw4_input,
        "realisation": realisation,
        "coastline": coastline,
        "srf": srf,
        "images": images,
    }
