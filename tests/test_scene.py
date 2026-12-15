"""Tests for preparing the scene."""

import gzip
import io
from pathlib import Path

import fake_sw4
import numpy as np
import pytest
import shapely

from shake_movie import palette, scene
from shake_movie.realisation import Realisation
from shake_movie.region import NEW_ZEALAND, NZTM
from shake_movie.sw4_images import GridGeometry, read_image

DATA = Path(__file__).parent / "data" / "sw4_images"


def test_rupture_follows_the_srf(sw4_run: dict[str, Path]) -> None:
    """The fault is the SRF's top row, rupturing when its column first slips."""
    rupture = scene.Rupture.from_srf(sw4_run["srf"], NZTM)
    assert len(rupture.segments) == 1
    line, start = rupture.segments[0]
    assert line.shape == (11, 2)
    assert start[5] == pytest.approx(0.0)
    np.testing.assert_allclose(rupture.hypocentre, line[5], atol=1.0)
    assert rupture.end_time == pytest.approx(5000 / 2800, rel=1e-5)
    assert not rupture.is_point
    assert rupture.ruptured(0.0) == []
    (middle,) = rupture.ruptured(1.0)
    assert len(middle) == 5


def test_tiny_ruptures_are_points(tmp_path: Path) -> None:
    """A rupture shorter than a few kilometres is drawn as an epicentre."""
    lon = np.array([[172.0, 172.001]])
    srf = fake_sw4.write_srf(
        tmp_path / "point.h5",
        [(lon, np.full_like(lon, -43.0), np.ones_like(lon), np.zeros_like(lon))],
    )
    assert scene.Rupture.from_srf(srf, NZTM).is_point


def _slipping_plane(
    tmp_path: Path, nstk: int = 4, ndip: int = 3
) -> tuple[Path, np.ndarray, np.ndarray]:
    """Write an SRF plane whose points slip 1 m more per column, one second
    after another, each in a 1 s pulse."""
    lon = np.tile(np.linspace(172.0, 172.1, nstk), (ndip, 1))
    lat = np.tile(np.linspace(-43.0, -43.02, ndip)[:, None], (1, nstk))
    tinit = np.tile(np.arange(nstk, dtype=float), (ndip, 1))
    slip = np.tile(np.arange(1.0, nstk + 1), (ndip, 1))
    srf = fake_sw4.write_srf(
        tmp_path / "slip.h5",
        [(lon, lat, np.ones_like(lon), tinit)],
        slip=[(slip, np.ones_like(slip))],
    )
    return srf, tinit, slip


def test_slip_follows_each_points_pulse(tmp_path: Path) -> None:
    """Each cell slips from its onset through its pulse to its total."""
    srf, _, slip = _slipping_plane(tmp_path)
    history = scene.Rupture.from_srf(srf, NZTM).slip
    assert history is not None
    (corners,) = history.corners
    assert corners.shape == (4, 5, 2)
    assert history.peak == pytest.approx(4.0)
    np.testing.assert_allclose(history.at(-1.0), 0.0)
    np.testing.assert_allclose(history.at(100.0), slip.ravel(), rtol=1e-4)
    # Halfway through a symmetric pulse, half the slip is done.
    midway = history.at(1.5).reshape(slip.shape)
    np.testing.assert_allclose(midway[:, 1], slip[:, 1] / 2, rtol=0.05)
    np.testing.assert_allclose(midway[:, 0], slip[:, 0], rtol=1e-4)
    np.testing.assert_allclose(midway[:, 2:], 0.0)


def test_large_srfs_slip_in_blocks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Past `MAX_SLIP_CELLS` points, cells are blocks with their mean slip."""
    monkeypatch.setattr(scene, "MAX_SLIP_CELLS", 4)
    srf, _, _ = _slipping_plane(tmp_path, nstk=6, ndip=4)
    history = scene.Rupture.from_srf(srf, NZTM).slip
    assert history is not None
    (corners,) = history.corners
    # 24 points over at most 4 cells: blocks of 3 x 3, the last ones short.
    assert corners.shape == (3, 3, 2)
    np.testing.assert_allclose(history.at(100.0), [2.0, 5.0, 2.0, 5.0], rtol=1e-4)
    assert history.peak == pytest.approx(5.0)


def test_srfs_without_slip_rates_have_no_slip(tmp_path: Path) -> None:
    """An SRF with no slip-rate pulses still gives the fault, without slip."""
    lon = np.tile(np.linspace(172.0, 172.1, 4), (2, 1))
    srf = fake_sw4.write_srf(
        tmp_path / "plain.h5",
        [(lon, np.full_like(lon, -43.0), np.ones_like(lon), np.zeros_like(lon))],
    )
    assert scene.Rupture.from_srf(srf, NZTM).slip is None


def test_multiple_planes_become_segments(tmp_path: Path) -> None:
    """Each SRF plane becomes its own fault segment."""
    planes = []
    for start in (172.0, 172.2):
        lon = np.tile(np.linspace(start, start + 0.15, 6), (3, 1))
        lat = np.full_like(lon, -42.5)
        planes.append(
            (
                lon,
                lat,
                np.ones_like(lon),
                np.arange(lon.size, dtype=float).reshape(lon.shape),
            )
        )
    rupture = scene.Rupture.from_srf(
        fake_sw4.write_srf(tmp_path / "two.h5", planes), NZTM
    )
    assert len(rupture.segments) == 2
    assert all(len(line) == 6 for line, _ in rupture.segments)


def test_planes_outline_their_surface_projection(tmp_path: Path) -> None:
    """Each plane's outline runs along its top edge and back along its bottom."""
    lon = np.tile(np.linspace(172.0, 172.15, 6), (3, 1))
    lat = np.array([[-42.5], [-42.52], [-42.54]]) + np.zeros_like(lon)
    srf = fake_sw4.write_srf(
        tmp_path / "dipping.h5",
        [(lon, lat, np.arange(3.0)[:, None] + np.zeros_like(lon), np.zeros_like(lon))],
    )
    rupture = scene.Rupture.from_srf(srf, NZTM)
    (outline,) = rupture.planes
    line, _ = rupture.segments[0]
    assert outline.shape == (12, 2)
    np.testing.assert_allclose(outline[:6], line)
    # The bottom edge comes back the other way, south of the top.
    assert outline[6, 0] > outline[11, 0]
    assert np.all(outline[6:, 1] < outline[:6, 1].min())


def test_footprint_outlines_neighbouring_planes_as_one(tmp_path: Path) -> None:
    """Planes meeting at a bend, with a small gap, share one outline."""
    planes = []
    for start, end in ((172.0, 172.15), (172.1505, 172.3)):
        lon = np.tile(np.linspace(start, end, 6), (3, 1))
        lat = np.array([[-42.5], [-42.52], [-42.54]]) + np.zeros_like(lon)
        if start > 172.0:
            lat = lat + np.linspace(0.0, 0.05, 6)
        planes.append(
            (lon, lat, np.arange(3.0)[:, None] + np.zeros_like(lon), np.zeros_like(lon))
        )
    rupture = scene.Rupture.from_srf(
        fake_sw4.write_srf(tmp_path / "bend.h5", planes), NZTM
    )
    (ring,) = rupture.footprint()
    np.testing.assert_allclose(ring[0], ring[-1])
    spacing = np.hypot(*np.diff(ring, axis=0).T)
    assert spacing.max() <= scene.FOOTPRINT_SPACING + 1.0


def test_gmt_and_wkb_coastlines_agree(tmp_path: Path, geometry: GridGeometry) -> None:
    """Both coastline formats load as map land polygons."""
    from conftest import write_square_coastline

    gmt = scene.load_coastline(
        write_square_coastline(tmp_path / "coast.gmt", geometry), NZTM
    )
    wkb = tmp_path / "coast.wkb.gz"
    with gzip.open(wkb, "wb") as handle:
        handle.write(shapely.to_wkb(gmt))
    assert scene.load_coastline(wkb, NZTM).equals(gmt)
    assert gmt.area == pytest.approx(30e3 * 60e3, rel=0.01)
    min_e, min_n, _, _ = gmt.bounds
    assert 1.4e6 < min_e < 1.6e6 and 5.1e6 < min_n < 5.2e6


def test_towns_are_loaded_largest_first() -> None:
    """The vendored town list loads in map coordinates, largest first."""
    towns = scene.load_towns(NEW_ZEALAND, NZTM)
    assert towns[0].population >= towns[-1].population
    christchurch = next(town for town in towns if town.name == "Christchurch")
    assert christchurch.easting == pytest.approx(1570700, abs=3000)
    assert christchurch.northing == pytest.approx(5180200, abs=3000)
    assert any(town.name == "Kaikōura" for town in towns)


def test_vendored_lakes_cover_inland_and_coastal_lakes() -> None:
    """The vendored lakes include high inland lakes and coastal lagoons."""
    lakes = scene.load_water(NEW_ZEALAND, NZTM)
    assert lakes.is_valid
    taupo = shapely.Point(1_855_800, 5_700_800)
    te_waihora = shapely.Point(1_560_400, 5_151_600)
    assert lakes.contains(taupo) and lakes.contains(te_waihora)
    assert not lakes.contains(shapely.Point(1_570_700, 5_180_200))  # Christchurch


def test_vendored_water_and_roads() -> None:
    """Rivers join the lakes, and roads are the state highway network."""
    water = scene.load_water(NEW_ZEALAND, NZTM)
    assert water.is_valid
    assert water.contains(shapely.Point(1_514_400, 5_221_070))  # Waimakariri
    assert water.contains(shapely.Point(1_855_800, 5_700_800))  # Taupō
    roads = scene.load_roads(NEW_ZEALAND, NZTM)
    assert roads.geom_type == "MultiLineString"
    assert 10_000e3 < roads.length < 12_500e3
    assert roads.distance(shapely.Point(1_570_700, 5_180_200)) < 3e3  # Christchurch


def test_line_coverage_draws_lines_at_width() -> None:
    """A road across the grid covers its own pixels and none far away."""
    road = shapely.LineString([(0, 30), (60, 30)])

    def _to_pixels(easting: np.ndarray, northing: np.ndarray) -> tuple:
        """Use metres as pixels, rows running south."""
        return easting, 59 - northing

    covered = scene.line_coverage(road, (0, 0, 60, 60), _to_pixels, (60, 60), 3.0)
    assert covered[29, 30] > 0.9
    assert covered[20, 30] == 0.0
    assert covered[:, 30].sum() == pytest.approx(3.0, abs=0.5)


def test_coverage_rasterises_holes() -> None:
    """Islands in a lake are left uncovered."""
    lake = shapely.Polygon(
        [(0, 0), (60, 0), (60, 60), (0, 60)], [[(20, 20), (40, 20), (40, 40), (20, 40)]]
    )

    def _to_pixels(easting: np.ndarray, northing: np.ndarray) -> tuple:
        """Use metres as pixels, rows running south."""
        return easting, 59 - northing

    covered = scene.coverage(lake, (0, 0, 60, 60), _to_pixels, (60, 60))
    assert covered[5, 5] > 0.9
    assert covered[30, 30] < 0.1


def test_scene_on_sw4_output(sw4_run: dict[str, Path], geometry: GridGeometry) -> None:
    """The scene lines SW4's terrain, the domain and the map up."""
    topo = read_image(DATA / "topo.cycle=00.z=0.topo.sw4img.h5")
    info = Realisation.read(sw4_run["realisation"])
    coastline = scene.load_coastline(sw4_run["coastline"], NZTM)
    built = scene.build_scene(
        geometry,
        topo.values,
        topo.grid_size,
        info.domain,
        coastline,
        coastline,
        scene.load_water(NEW_ZEALAND, NZTM),
        scene.load_roads(NEW_ZEALAND, NZTM),
        scene.load_towns(NEW_ZEALAND, NZTM),
        NEW_ZEALAND,
        scene.Rupture.from_srf(sw4_run["srf"], NZTM),
        "Mw 6.0 earthquake",
        "Somewhere",
        False,
    )
    assert built.terrain_texture.shape == (*topo.values.shape, 3)
    # The domain covers x 10-30 km, y 10-40 km of the 1 km grid.
    assert built.wave_inside.sum() == 21 * 31
    # Relief is drawn over the domain only; the absorbing layer is flat map.
    i, j = built.mesh_index
    assert i.min() >= 10 and i.max() <= 30 and j.min() >= 10 and j.max() <= 40
    hill_e, hill_n = geometry.to_map(14e3, 33e3)
    # Draping heights are resampled at 500 m, which rounds off the 2 km wide peak.
    assert built.height_at(hill_e, hill_n) == pytest.approx(1000.0, rel=0.15)
    assert built.height_at(*geometry.to_map(14e3, 38e3)) < 200.0
    sea_e, sea_n = geometry.to_map(35e3, 33e3)
    assert built.height_at(sea_e, sea_n) == 0.0
    # Shaking is faint at sea and absent outside the domain.
    levels = np.array([0.0, scene.palette.SEA_SHAKING_OPACITY, 1.0])
    assert np.isclose(built.wave_opacity[..., None], levels).any(axis=-1).all()
    assert (built.wave_opacity == 1.0).any() and np.isclose(
        built.wave_opacity, levels[1]
    ).any()


def test_inset_outline_keeps_only_large_islands_on_the_mainland_map() -> None:
    """Islands off the inset or too small to see are dropped."""
    coastline = shapely.MultiPolygon(
        [
            shapely.box(1_500_000, 5_000_000, 1_600_000, 5_100_000),  # on the map
            shapely.box(1_700_000, 5_200_000, 1_701_000, 5_201_000),  # too small
            shapely.box(2_500_000, 5_000_000, 2_600_000, 5_100_000),  # the Chathams
        ]
    )
    outline = scene.inset_outline(coastline, NEW_ZEALAND.inset_bounds)
    assert len(outline) == 1
    assert outline[0].shape[1] == 2
    assert outline[0][:, 0].min() == pytest.approx(1_500_000)


def test_cache_directory_follows_xdg_cache_home(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`$XDG_CACHE_HOME` wins; unset or empty, the cache is under `~/.cache`."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    assert scene.cache_directory() == tmp_path / "xdg" / "shake_movie"
    monkeypatch.setenv("XDG_CACHE_HOME", "")
    assert scene.cache_directory() == tmp_path / "home" / ".cache" / "shake_movie"
    monkeypatch.delenv("XDG_CACHE_HOME")
    assert scene.cache_directory() == tmp_path / "home" / ".cache" / "shake_movie"


def test_download_coastline_fetches_once_into_the_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The coastline is downloaded into a new cache directory, then reused."""
    cache = tmp_path / "deep" / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    requests = []

    def _urlopen(url: str, timeout: float) -> io.BytesIO:
        requests.append((url, timeout))
        return io.BytesIO(b"> ring\n172 -43\n")

    monkeypatch.setattr(scene.urllib.request, "urlopen", _urlopen)
    path = scene.download_coastline()
    assert path == cache / "shake_movie" / "NZ.gmt"
    assert path.read_bytes() == b"> ring\n172 -43\n"
    assert requests == [(scene.LINZ_COASTLINE_URL, 120)]
    # Only the finished file is left behind, not the partial download.
    assert sorted(p.name for p in path.parent.iterdir()) == ["NZ.gmt"]

    # Cached: a second call neither downloads nor rewrites it.
    assert scene.download_coastline() == path
    assert len(requests) == 1
    assert path.read_bytes() == b"> ring\n172 -43\n"


def test_download_coastline_reuses_an_existing_cache_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An existing (but empty) cache directory is fine to download into."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    (tmp_path / "shake_movie").mkdir()
    monkeypatch.setattr(
        scene.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"x")
    )
    assert scene.download_coastline().read_bytes() == b"x"


def _identity_pixels(easting: np.ndarray, northing: np.ndarray) -> tuple:
    """Use metres as pixels, rows running south."""
    return easting, 59 - northing


def test_coverage_ignores_parts_that_are_not_polygons() -> None:
    """Points and lines mixed in with polygons cover nothing themselves."""
    mixed = shapely.GeometryCollection(
        [
            shapely.box(0, 0, 20, 60),
            shapely.LineString([(40, 0), (40, 60)]),
            shapely.Point(50, 30),
        ]
    )
    covered = scene.coverage(mixed, (0, 0, 60, 60), _identity_pixels, (60, 60))
    assert covered[30, 10] > 0.9
    np.testing.assert_array_equal(covered[:, 30:], 0.0)


def test_line_coverage_ignores_parts_that_are_not_lines() -> None:
    """Polygons and points mixed in with roads are not drawn."""
    mixed = shapely.GeometryCollection(
        [
            shapely.LineString([(0, 30), (60, 30)]),
            shapely.box(5, 5, 25, 20),
            shapely.Point(50, 50),
        ]
    )
    covered = scene.line_coverage(
        mixed, (0, 0, 60, 60), _identity_pixels, (60, 60), 3.0
    )
    assert covered[29, 30] > 0.9
    np.testing.assert_array_equal(covered[40:55, :], 0.0)
    np.testing.assert_array_equal(covered[:20, :], 0.0)


def _srf_points(slip: list[float], nt1: list[int], tinit: list[float]) -> np.ndarray:
    """SRF `POINTS` records for a 2 x 2 plane."""
    dtype = np.dtype(
        [
            (name, "<i4" if name == "NT1" else "<f4")
            for name in ("LON", "LAT", "TINIT", "DT", "SLIP1", "NT1")
        ]
    )
    points = np.zeros(4, dtype=dtype)
    points["LON"] = [172.0, 172.01, 172.0, 172.01]
    points["LAT"] = [-43.0, -43.0, -43.01, -43.01]
    points["TINIT"] = tinit
    points["DT"] = 0.5
    points["SLIP1"] = slip
    points["NT1"] = nt1
    return points


def test_points_without_a_pulse_slip_all_at_once() -> None:
    """A point with no slip-rate samples, or only zero rates, slips its total
    the moment it starts."""
    points = _srf_points([2.0, 3.0, 4.0, 0.0], [0, 2, 2, 0], [1.0, 0.0, 0.0, 0.0])
    # Point 1 has a 1 s pulse; point 2's two rates are both zero.
    rates = np.array([1.0, 1.0, 0.0, 0.0], np.float32)
    history = scene.Slip.from_points(points, rates, [(2, 2)], NZTM)
    assert history is not None
    np.testing.assert_allclose(history.duration, [0.0, 1.0, 0.0, 0.0])
    np.testing.assert_allclose(history.at(0.5), [0.0, 1.5, 4.0, 0.0], rtol=1e-4)
    np.testing.assert_allclose(history.at(1.0), [2.0, 3.0, 4.0, 0.0], rtol=1e-4)
    assert history.peak == pytest.approx(4.0)


def test_planes_too_thin_have_no_slip() -> None:
    """A plane only one point down dip or along strike has no cells to draw."""
    points = _srf_points([1.0] * 4, [0] * 4, [0.0] * 4)
    rates = np.zeros(0, np.float32)
    assert scene.Slip.from_points(points, rates, [(1, 4)], NZTM) is None
    assert scene.Slip.from_points(points, rates, [(4, 1)], NZTM) is None
    assert scene.Slip.from_points(points, rates, [(2, 2)], NZTM) is not None


def _map_slope(azimuth: float, spacing: float) -> np.ndarray:
    """A plane on SW4's grid that rises to the south-east on the map, facing NW."""
    i, j = np.meshgrid(np.arange(50), np.arange(60), indexing="ij")
    x, y = i * spacing, j * spacing
    az = np.radians(azimuth)
    easting = x * np.sin(az) + y * np.cos(az)
    northing = x * np.cos(az) - y * np.sin(az)
    return ((easting - northing) * 0.2).astype(np.float32)


@pytest.mark.parametrize("azimuth", [0.0, 30.0, 90.0, 145.0, 270.0])
def test_hillshade_lights_slopes_from_the_north_west_on_the_map(
    azimuth: float,
) -> None:
    """A NW-facing slope is lit, the SE-facing one shaded, whatever the grid's bearing."""
    spacing = 100.0
    facing_nw = _map_slope(azimuth, spacing)
    lit = scene.hillshade(facing_nw, spacing, azimuth)
    shaded = scene.hillshade(-facing_nw, spacing, azimuth)
    flat = scene.hillshade(np.zeros_like(facing_nw), spacing, azimuth)

    np.testing.assert_allclose(flat, np.sin(np.radians(scene.LIGHT_ALTITUDE)))
    assert np.all(lit > flat)
    assert np.all(shaded < flat)
    np.testing.assert_allclose(
        lit, scene.hillshade(_map_slope(0.0, spacing), spacing, 0.0), atol=1e-5
    )
    np.testing.assert_allclose(
        shaded, scene.hillshade(-_map_slope(0.0, spacing), spacing, 0.0), atol=1e-5
    )


def test_tint_colours_sea_and_lakes() -> None:
    """Lakes show only on land, and the sea darkens from the coast to far offshore."""
    spacing = 1000.0
    elevation = np.full((1, 200), 100.0, dtype=np.float32)
    land = np.zeros((1, 200), dtype=np.float32)
    land[:, :20] = 1.0
    water = np.zeros((1, 200), dtype=np.float32)
    water[:, 10] = 1.0
    water[:, 100] = 1.0

    rgb = scene.tint(elevation, land, water, None, spacing, palette.LAND_STOPS)
    dry = scene.tint(
        elevation, land, np.zeros_like(water), None, spacing, palette.LAND_STOPS
    )

    np.testing.assert_allclose(rgb[0, 10], scene.hex_rgb(palette.LAKE), atol=1e-6)
    np.testing.assert_allclose(rgb[0, 100], dry[0, 100])
    np.testing.assert_allclose(rgb[0, 20], scene.hex_rgb(palette.SEA_NEAR), atol=0.01)
    assert (199 - 19) * spacing >= palette.SEA_FADE_DISTANCE
    np.testing.assert_allclose(rgb[0, 199], scene.hex_rgb(palette.SEA_FAR), atol=1e-6)

    flat = np.full_like(elevation, np.sin(np.radians(scene.LIGHT_ALTITUDE)))
    np.testing.assert_allclose(
        scene.tint(elevation, land, water, flat, spacing, palette.LAND_STOPS),
        rgb,
        atol=1e-6,
    )


def test_dim_greys_and_darkens_each_pixel_by_its_amount() -> None:
    """Outside the domain each pixel turns 65% towards its own grey and darkens
    to 68.5%; inside it is untouched, and part-way it blends the two."""
    rgb = np.array(
        [
            [[0.9, 0.3, 0.0], [0.5, 0.5, 0.5], [0.0, 0.0, 1.0]],
            [[1.0, 1.0, 1.0], [0.2, 0.8, 0.2], [0.0, 0.0, 0.0]],
        ],
        dtype=np.float32,
    )
    darken = 1 - scene.OUTSIDE_DIM * 0.7
    assert darken == pytest.approx(0.685)

    np.testing.assert_allclose(scene.dim(rgb, np.zeros((2, 3), np.float32)), rgb)

    outside = scene.dim(rgb, np.ones((2, 3), np.float32))
    # (0.9, 0.3, 0.0) has grey 0.4: 0.35 of the colour plus 0.65 of the grey.
    np.testing.assert_allclose(
        outside[0, 0], np.array([0.575, 0.365, 0.26]) * 0.685, rtol=1e-6
    )
    # Greys only darken, each by its own brightness.
    np.testing.assert_allclose(outside[0, 1], 0.5 * 0.685, rtol=1e-6)
    np.testing.assert_allclose(outside[1, 0], 0.685, rtol=1e-6)
    np.testing.assert_allclose(outside[1, 2], 0.0, atol=1e-7)
    # (0.2, 0.8, 0.2) has grey 0.4.
    np.testing.assert_allclose(
        outside[1, 1], np.array([0.33, 0.54, 0.33]) * 0.685, rtol=1e-6
    )

    amount = np.array([[0.5, 0.0, 1.0], [0.25, 0.5, 0.0]], np.float32)
    blended = scene.dim(rgb, amount)
    np.testing.assert_allclose(
        blended, rgb * (1 - amount[..., None]) + outside * amount[..., None], rtol=1e-6
    )
    np.testing.assert_allclose(
        blended[0, 0], (rgb[0, 0] + outside[0, 0]) / 2, rtol=1e-6
    )


def _pulsed_points() -> tuple[np.ndarray, np.ndarray]:
    """A 2 x 2 plane whose points slip at constant rates over pulses of 0.5 s,
    2 s, none at all and 1 s, so their slip grows linearly through each pulse."""
    points = _srf_points([2.0, 4.0, 3.0, 1.0], [2, 4, 0, 2], [0.0, 1.0, 0.0, 0.0])
    points["DT"] = [0.25, 0.5, 0.5, 0.5]
    return points, np.ones(8, np.float32)


def test_slip_grows_linearly_through_pulses_shorter_and_longer_than_a_second() -> None:
    """Constant slip rates slip each point in proportion to how much of its
    pulse has passed: nothing at its onset, all of it once its pulse is over."""
    points, rates = _pulsed_points()
    history = scene.Slip.from_points(points, rates, [(2, 2)], NZTM)
    assert history is not None
    np.testing.assert_allclose(history.duration, [0.5, 2.0, 0.0, 1.0])

    np.testing.assert_allclose(history.at(-0.1), [0.0, 0.0, 0.0, 0.0])
    # At its onset a pulsed point has not slipped yet; the pulse-less one has.
    np.testing.assert_allclose(history.at(0.0), [0.0, 0.0, 3.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(history.at(0.01), [0.04, 0.0, 3.0, 0.01], rtol=1e-4)
    np.testing.assert_allclose(history.at(0.25), [1.0, 0.0, 3.0, 0.25], rtol=1e-5)
    np.testing.assert_allclose(history.at(1.5), [2.0, 1.0, 3.0, 1.0], rtol=1e-5)
    np.testing.assert_allclose(history.at(2.0), [2.0, 2.0, 3.0, 1.0], rtol=1e-5)
    # Long after the pulses, each point holds its total rather than running on.
    np.testing.assert_allclose(history.at(3.0), [2.0, 4.0, 3.0, 1.0], rtol=1e-5)
    np.testing.assert_allclose(history.at(50.0), [2.0, 4.0, 3.0, 1.0], rtol=1e-5)
    assert history.peak == pytest.approx(4.0)


def test_slip_of_a_plane_drawn_as_a_single_cell(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When the whole plane is one block, its one cell slips the points' mean."""
    monkeypatch.setattr(scene, "MAX_SLIP_CELLS", 1)
    points, rates = _pulsed_points()
    history = scene.Slip.from_points(points, rates, [(2, 2)], NZTM)
    assert history is not None
    (corners,) = history.corners
    assert corners.shape == (2, 2, 2)
    np.testing.assert_array_equal(history.cell, [0, 0, 0, 0])
    np.testing.assert_allclose(history.at(0.25), [(1.0 + 3.0 + 0.25) / 4], rtol=1e-5)
    np.testing.assert_allclose(history.at(50.0), [2.5], rtol=1e-5)
    assert history.peak == pytest.approx(2.5)


def _rupture(
    segments: list[tuple[np.ndarray, np.ndarray]] | None = None,
    planes: list[np.ndarray] | None = None,
) -> scene.Rupture:
    """A rupture built directly from NZTM segments and plane outlines."""
    return scene.Rupture(segments or [], np.zeros(2), 0.0, planes or [])


def test_ruptured_splits_the_fault_where_points_have_not_started() -> None:
    """Runs of started points become polylines; points starting exactly now
    count as started; a single started point is not a line."""
    start = np.array([0.0, 1.0, 9.0, 0.0, 0.5, 1.0, 9.0, 0.0, 9.0, 1.0, 0.0])
    line = np.column_stack([np.arange(11.0) * 100, np.zeros(11)])
    rupture = _rupture([(line, start)])

    parts = rupture.ruptured(1.0)
    assert len(parts) == 3
    np.testing.assert_array_equal(parts[0], line[[0, 1]])
    np.testing.assert_array_equal(parts[1], line[[3, 4, 5]])
    np.testing.assert_array_equal(parts[2], line[[9, 10]])

    # Just before 1 s, points starting at 1 s have not ruptured.
    before = rupture.ruptured(0.999)
    assert [len(part) for part in before] == [2]
    np.testing.assert_array_equal(before[0], line[[3, 4]])

    (whole,) = rupture.ruptured(9.0)
    np.testing.assert_array_equal(whole, line)
    assert rupture.ruptured(-0.1) == []


def _box(min_e: float, min_n: float, max_e: float, max_n: float) -> np.ndarray:
    """A rectangular plane outline, top edge then bottom edge back."""
    return np.array([[min_e, max_n], [max_e, max_n], [max_e, min_n], [min_e, min_n]])


def test_footprint_keeps_the_planes_corners_sharp() -> None:
    """Overlapping planes forming an L outline exactly their union: convex and
    reflex corners stay square, and the outline neither grows nor shrinks."""
    long_plane = _box(1_500_000.0, 5_100_000.0, 1_510_000.0, 5_102_000.0)
    cross_plane = _box(1_500_000.0, 5_100_000.0, 1_502_000.0, 5_110_000.0)
    rupture = _rupture(planes=[long_plane, cross_plane])

    (ring,) = rupture.footprint()
    expected = shapely.union_all(
        [shapely.Polygon(long_plane), shapely.Polygon(cross_plane)]
    )
    outline = shapely.Polygon(ring)
    assert outline.area == pytest.approx(expected.area, rel=1e-9)
    assert outline.symmetric_difference(expected).area < 1.0
    # The reflex corner of the L is a vertex of the outline.
    assert np.hypot(*(ring - [1_502_000.0, 5_102_000.0]).T).min() < 1e-6
    spacing = np.hypot(*np.diff(ring, axis=0).T)
    assert spacing.max() <= scene.FOOTPRINT_SPACING + 1e-6


def test_footprint_keeps_holes_wider_than_the_closing() -> None:
    """Planes around a wide gap outline it as a hole."""
    planes = [
        _box(0.0, 0.0, 10_000.0, 2_000.0),
        _box(0.0, 8_000.0, 10_000.0, 10_000.0),
        _box(0.0, 0.0, 2_000.0, 10_000.0),
        _box(8_000.0, 0.0, 10_000.0, 10_000.0),
    ]
    rings = _rupture(planes=planes).footprint()
    assert len(rings) == 2
    areas = sorted(shapely.Polygon(ring).area for ring in rings)
    assert areas == pytest.approx([6_000.0**2, 10_000.0**2])


def _height_scene(height: np.ndarray, bounds: tuple) -> scene.Scene:
    """A scene with only a height grid set."""
    empty = np.zeros((0, 0))
    return scene.Scene(
        mesh_easting=empty,
        mesh_northing=empty,
        mesh_elevation=empty.astype(np.float32),
        mesh_texture_uv=empty,
        mesh_index=(empty.astype(np.int64), empty.astype(np.int64)),
        terrain_texture=empty.astype(np.uint8),
        context_bounds=bounds,
        context_texture=empty.astype(np.uint8),
        wave_stride=1,
        wave_opacity=empty.astype(np.float32),
        wave_easting=empty,
        wave_northing=empty,
        wave_inside=empty.astype(bool),
        height_bounds=bounds,
        height=height,
        domain=np.zeros((4, 2)),
        inset_land=[],
        towns=[],
        rupture=_rupture(),
        title="",
        location="",
        is_real=False,
    )


def test_height_at_interpolates_the_north_up_grid() -> None:
    """Heights are bilinear between grid points, the first row northmost, and
    0 off the grid; the result has the shape of the query."""
    rows, columns = np.meshgrid(np.arange(3.0), np.arange(4.0), indexing="ij")
    height = (100 * rows + 10 * columns + 5).astype(np.float32)
    built = _height_scene(height, (0.0, 0.0, 300.0, 200.0))

    # Corners: north-west is row 0, column 0; south-east the last of each.
    assert built.height_at(0.0, 200.0) == pytest.approx(5.0)
    assert built.height_at(300.0, 0.0) == pytest.approx(235.0)
    assert built.height_at(0.0, 0.0) == pytest.approx(205.0)
    assert np.shape(built.height_at(0.0, 0.0)) == ()
    # Between points, bilinearly: row 0.5, column 1.5.
    assert built.height_at(150.0, 150.0) == pytest.approx(70.0)
    # Off the grid, the ground is at sea level.
    off = built.height_at(np.array([[-200.0, 500.0]]), np.array([[100.0, 100.0]]))
    assert off.shape == (1, 2)
    np.testing.assert_array_equal(off, 0.0)
    assert built.height_at(100.0, 400.0) == 0.0


@pytest.mark.parametrize(
    ("size", "spacing", "target", "max_pixels", "expected"),
    [
        (51, 1000.0, 1000.0, 4096, 1),  # one point per pixel
        (51, 1000.0, 100.0, 4096, 1),  # finer than the grid: never below 1
        (51, 100.0, 640.0, 10**9, 6),  # the target spacing wins
        (51, 1000.0, 1000.0, 16, 4),  # the pixel budget wins
        (100, 100.0, 300.0, 10, 10),  # the budget, over the spacing
        (100, 100.0, 1200.0, 10, 12),  # the spacing, over the budget
    ],
)
def test_stride_meets_the_spacing_and_the_pixel_budget(
    size: int, spacing: float, target: float, max_pixels: int, expected: int
) -> None:
    """The stride is the coarser of the target spacing and the pixel budget."""
    assert scene._stride(size, spacing, target, max_pixels) == expected


def _build(
    sw4_run: dict[str, Path],
    geometry: GridGeometry,
    topo: np.ndarray,
    spacing: float,
    coastline: Path | None = None,
) -> scene.Scene:
    """Build the fixture run's scene over a given topography."""
    info = Realisation.read(sw4_run["realisation"])
    return scene.build_scene(
        geometry,
        topo,
        spacing,
        info.domain,
        scene.load_coastline(coastline or sw4_run["coastline"]),
        shapely.GeometryCollection(),
        shapely.GeometryCollection(),
        scene.Rupture.from_srf(sw4_run["srf"]),
        "Mw 6.0 earthquake",
        "Somewhere",
        False,
    )


def test_missing_topography_is_sea_level(
    sw4_run: dict[str, Path], geometry: GridGeometry
) -> None:
    """NaNs in SW4's topography are treated as 0 m."""
    flat = _build(sw4_run, geometry, np.zeros((41, 51), np.float32), 1000.0)
    missing = _build(sw4_run, geometry, np.full((41, 51), np.nan, np.float32), 1000.0)
    np.testing.assert_array_equal(missing.height, 0.0)
    np.testing.assert_array_equal(missing.mesh_elevation, 0.0)
    np.testing.assert_array_equal(missing.terrain_texture, flat.terrain_texture)


def _write_corner_coastline(path: Path, geometry: GridGeometry) -> Path:
    """Write a GMT coastline making the grid's x < 25 km, y < 30 km corner land."""
    from conftest import _lon_lat

    corners = [(-5e3, -5e3), (25e3, -5e3), (25e3, 30e3), (-5e3, 30e3), (-5e3, -5e3)]
    lines = [">"] + [
        " ".join(f"{v:.6f}" for v in _lon_lat(geometry, x, y)) for x, y in corners
    ]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_strided_terrain_textures_keep_the_coastline_in_place(
    tmp_path: Path,
    sw4_run: dict[str, Path],
    geometry: GridGeometry,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Over the texture's pixel budget, land is still mapped to the right
    grid points through the coarser texture."""
    monkeypatch.setattr(scene, "TEXTURE_MAX_PIXELS", 16)
    coastline = _write_corner_coastline(tmp_path / "corner.gmt", geometry)
    built = _build(sw4_run, geometry, np.zeros((41, 51), np.float32), 1000.0, coastline)
    # Every fourth point of the 41 x 51 grid.
    assert built.terrain_texture.shape == (11, 13, 3)
    assert built.wave_stride == 1
    # Inside the domain (x 10-30 km, y 10-40 km) shaking is opaque on land
    # and faint at sea, on both sides of the corner.
    sea = scene.palette.SEA_SHAKING_OPACITY
    np.testing.assert_array_equal(built.wave_opacity[10:24, 10:29], 1.0)
    np.testing.assert_allclose(built.wave_opacity[10:31, 32:41], sea)
    np.testing.assert_allclose(built.wave_opacity[26:31, 10:41], sea)
    np.testing.assert_array_equal(built.wave_opacity[:10], 0.0)
    np.testing.assert_array_equal(built.wave_opacity[:, 41:], 0.0)
    # Texture pixels are every 4 km: land (dimmed to x = 8 km, then inside
    # the domain to 20 km, up to y = 28 km) and sea inside the domain beyond.
    texture = built.terrain_texture.astype(int).sum(axis=-1)
    np.testing.assert_array_equal(texture[0:3, 3], texture[0, 3])
    np.testing.assert_array_equal(texture[3:6, 3:8], texture[3, 3])
    assert texture[3, 3] > texture[0, 3]
    assert texture[5, 3] != texture[7, 3]
    assert texture[4, 7] != texture[4, 9]


def test_coarse_grids_map_their_whole_extent(
    sw4_run: dict[str, Path], geometry: GridGeometry
) -> None:
    """On a 5 km grid the land reaches every corner point of the texture."""
    built = _build(sw4_run, geometry, np.zeros((9, 11), np.float32), 5000.0)
    assert built.terrain_texture.shape == (9, 11, 3)
    texture = built.terrain_texture.astype(int)
    # Flat land outside the domain is (near enough) one colour, right into
    # the corners.
    for corner in (texture[0, 0], texture[0, 10]):
        np.testing.assert_allclose(corner, texture[1, 1], atol=3)
