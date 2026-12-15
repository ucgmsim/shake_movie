"""Tests for reading SW4 surface images and placing them on the map.

The fixtures in `tests/data/sw4_images` were written by SW4 itself
(`input.sw4`, a 40 x 50 km grid at 1 km spacing, rotated 30 degrees, with a
Gaussian hill at (x, y) = (14, 33) km and a point source at (22, 17) km).
SW4's own `lat` and `lon` images pin down the georeferencing.
"""

from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from typing import ClassVar, Self

import fake_sw4
import h5py
import hdf5plugin
import numpy as np
import numpy.typing as npt
import pytest
from pyproj import Transformer

from shake_movie import sw4_images
from shake_movie.region import NZTM

DATA = Path(__file__).parent / "data" / "sw4_images"
SPACING = 1000.0


@pytest.fixture
def geometry() -> sw4_images.GridGeometry:
    """The fixture grid's geometry."""
    return sw4_images.GridGeometry.from_sw4_input(DATA / "input.sw4", NZTM)


def test_image_orientation_matches_sw4_axes() -> None:
    """The topography peaks over the Gaussian hill, at i = x / h, j = y / h."""
    topo = sw4_images.read_image(DATA / "topo.cycle=00.z=0.topo.sw4img.h5")
    assert topo.values.shape == (41, 51)
    assert topo.grid_size == SPACING
    i, j = np.unravel_index(np.argmax(topo.values), topo.values.shape)
    assert (i, j) == (14, 33)
    assert topo.values[i, j] == pytest.approx(1000.0, rel=1e-3)


def test_shaking_is_centred_on_the_source() -> None:
    """Early ground motion peaks above the source at (22, 17) km."""
    image = sw4_images.read_image(DATA / "surf_mag.cycle=04.z=0.mag.sw4img.h5")
    i, j = np.unravel_index(np.argmax(image.values), image.values.shape)
    assert abs(i - 22) <= 1
    assert abs(j - 17) <= 1


def test_find_images_orders_by_cycle() -> None:
    """Images are found by prefix and mode, in cycle order."""
    paths = sw4_images.find_images(DATA, "surf_mag", "mag")
    assert [path.name.split(".")[1] for path in paths] == [
        "cycle=04",
        "cycle=08",
        "cycle=16",
    ]
    assert sw4_images.find_images(DATA, "surf", "mag") == []


def test_image_sequence_interpolates_in_time() -> None:
    """Sampling between two images blends them by time."""
    paths = sw4_images.find_images(DATA, "surf_mag", "mag")
    sequence = sw4_images.ImageSequence(paths)
    first, second = (sw4_images.read_image(path) for path in paths[:2])
    middle = 0.5 * (first.time + second.time)
    np.testing.assert_allclose(
        sequence.at(middle), 0.5 * (first.values + second.values), rtol=1e-5
    )
    np.testing.assert_allclose(sequence.at(-10.0), first.values)
    assert sequence.end_time == pytest.approx(4.0)
    peak = sequence.maximum()
    assert np.all(peak >= first.values)


def test_projection_string_is_built_like_sw4(
    geometry: sw4_images.GridGeometry,
) -> None:
    """The PROJ string matches the one SW4 assembles from the grid command."""
    assert (
        geometry.projection
        == "+proj=tmerc +ellps=GRS80 +lon_0=173 +lat_0=0 +k_0=0.9996"
    )
    assert geometry.azimuth == 30.0


def test_projection_keeps_the_scale_factors_digits() -> None:
    """The scale factor keeps the 15 digits SW4 writes, not six: 1e-6 is a
    metre over a 1000 km grid."""
    geometry = sw4_images.GridGeometry.from_grid_command(
        {"proj": "tmerc", "lon": "172", "lat": "-43", "scale": "0.99961234567"},
        NZTM,
    )
    assert geometry.projection == "+proj=tmerc +k_0=0.99961234567"


def test_georeferencing_matches_sw4_lat_lon(
    geometry: sw4_images.GridGeometry,
) -> None:
    """Every grid point lands within float32 rounding of SW4's own lat/lon."""
    lat = sw4_images.read_image(DATA / "lat.cycle=00.z=0.lat.sw4img.h5").values
    lon = sw4_images.read_image(DATA / "lon.cycle=00.z=0.lon.sw4img.h5").values
    i, j = np.meshgrid(*map(np.arange, lat.shape), indexing="ij")
    easting, northing = geometry.to_map(i * SPACING, j * SPACING)
    to_map = Transformer.from_crs(sw4_images.SW4_GEOGRAPHIC_CRS, NZTM, always_xy=True)
    sw4_easting, sw4_northing = to_map.transform(lon, lat)
    error = np.hypot(easting - sw4_easting, northing - sw4_northing)
    assert error.max() < 2.0


def test_from_map_inverts_to_map(geometry: sw4_images.GridGeometry) -> None:
    """Grid coordinates survive a round trip through map coordinates."""
    x = np.array([0.0, 12_345.0, 40_000.0])
    y = np.array([0.0, 31_000.0, 50_000.0])
    back_x, back_y = geometry.from_map(*geometry.to_map(x, y))
    np.testing.assert_allclose(back_x, x, atol=1e-3)
    np.testing.assert_allclose(back_y, y, atol=1e-3)


def test_grid_without_projection_is_rejected() -> None:
    """A grid with no map projection cannot be placed on a map."""
    with pytest.raises(ValueError, match="proj"):
        sw4_images.GridGeometry.from_grid_command({"x": "1000", "h": "100"}, NZTM)


def _write_ramp(directory: Path, cycle: int, time: float) -> Path:
    """Write a small image whose values are `time + 10 i + j`."""
    i, j = np.meshgrid(*map(np.arange, (3, 4)), indexing="ij")
    return fake_sw4.write_image(
        directory, "surf_mag", "mag", cycle, time, time + 10.0 * i + j, SPACING
    )


def test_read_image_returns_float32_in_sw4_layout(tmp_path: Path) -> None:
    """Values come back as float32 `(ni, nj)` even from double-precision files."""
    path = _write_ramp(tmp_path, 1, 0.25)
    with h5py.File(path, "r+") as handle:
        patches = handle["patches"][:]
        del handle["patches"]
        handle.create_dataset("patches", data=patches.astype(np.float64))
    image = sw4_images.read_image(path)
    assert image.time == 0.25
    assert image.grid_size == SPACING
    assert image.values.dtype == np.float32
    assert image.values.shape == (3, 4)
    assert image.values[2, 1] == pytest.approx(0.25 + 21.0)
    assert sw4_images.read_image_time(path) == 0.25
    assert sw4_images.read_image_shape(path) == (3, 4)


@pytest.mark.parametrize(("plane", "npatch"), [(0, 1), (2, 3), (1, 2)])
def test_read_image_rejects_other_planes_and_patches(
    tmp_path: Path, plane: int, npatch: int
) -> None:
    """Only single-patch z-plane images can be read."""
    path = _write_ramp(tmp_path, 1, 0.0)
    with h5py.File(path, "r+") as handle:
        handle["plane"][0] = plane
        handle["npatch"][0] = npatch
    with pytest.raises(ValueError, match="is not a single-patch SW4 z-plane image"):
        sw4_images.read_image(path)


def test_find_images_skips_names_that_do_not_parse(tmp_path: Path) -> None:
    """Files matching the glob but not SW4's naming scheme are ignored."""
    paths = [_write_ramp(tmp_path, cycle, 0.1 * cycle) for cycle in (20, 3)]
    (tmp_path / "surf_mag.cycle=last.mag.sw4img.h5").touch()
    assert sw4_images.find_images(tmp_path, "surf_mag", "mag") == paths[::-1]


def test_image_sequence_needs_two_images(tmp_path: Path) -> None:
    """One image is rejected; two are enough to interpolate between."""
    first = _write_ramp(tmp_path, 0, 0.0)
    with pytest.raises(ValueError, match="^An image sequence needs at least two"):
        sw4_images.ImageSequence([first])
    second = _write_ramp(tmp_path, 1, 2.0)
    sequence = sw4_images.ImageSequence([second, first])
    assert sequence.paths == [first, second]
    np.testing.assert_allclose(sequence.times, [0.0, 2.0])
    np.testing.assert_allclose(
        sequence.at(0.5), sw4_images.read_image(first).values + 0.5
    )


def test_image_sequence_keeps_input_order_for_equal_times(tmp_path: Path) -> None:
    """Images sharing a time stay in the order they were given."""
    paths = [_write_ramp(tmp_path, cycle, float(cycle // 10)) for cycle in range(40)]
    given = paths[::-1]
    sequence = sw4_images.ImageSequence(given)
    expected = [
        path
        for time in range(4)
        for path in given
        if path in paths[10 * time : 10 * time + 10]
    ]
    assert sequence.paths == expected


def test_image_sequence_clamps_after_the_last_image(tmp_path: Path) -> None:
    """Times at or past the end give the last image, not an extrapolation."""
    paths = [_write_ramp(tmp_path, cycle, float(cycle)) for cycle in range(4)]
    sequence = sw4_images.ImageSequence(paths)
    last = sw4_images.read_image(paths[-1]).values
    np.testing.assert_allclose(sequence.at(3.0), last)
    np.testing.assert_allclose(sequence.at(10.0), last)
    np.testing.assert_allclose(sequence.at(2.25), last - 0.75)


def test_image_sequence_caches_the_two_nearest_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only the two images nearest the requested one stay cached."""
    paths = [_write_ramp(tmp_path, cycle, float(cycle)) for cycle in range(3)]
    sequence = sw4_images.ImageSequence(paths)
    reads: list[int] = []
    read_image = sw4_images.read_image

    def counting_read_image(path: Path) -> sw4_images.SurfaceImage:
        reads.append(paths.index(path))
        return read_image(path)

    monkeypatch.setattr(sw4_images, "read_image", counting_read_image)
    base = read_image(paths[0]).values
    for time in (0.5, 1.5, 1.75, 0.25):
        np.testing.assert_allclose(sequence.at(time), base + time, rtol=1e-6)
    assert reads == [0, 1, 2, 0]


def test_parse_sw4_input_skips_comments_and_blank_lines(tmp_path: Path) -> None:
    """Comments and blank lines are ignored; repeated commands are kept in order."""
    path = tmp_path / "input.sw4"
    path.write_text(
        "# a comment\n"
        "\n"
        "   \n"
        "grid h=100 proj=tmerc  # trailing comment\n"
        "imagehdf5 mode=mag file='a b'\n"
        "imagehdf5 mode=hmax expr=x=1\n"
    )
    assert sw4_images.parse_sw4_input(path) == {
        "grid": [{"h": "100", "proj": "tmerc"}],
        "imagehdf5": [
            {"mode": "mag", "file": "a b"},
            {"mode": "hmax", "expr": "x=1"},
        ],
    }


# SW4's compressed layout: `patch0` of HDF5 shape (nj, ni) in C order, ZFP.


def _write_grid(
    directory: Path,
    cycle: int,
    time: float,
    shape: tuple[int, int] = (37, 23),
    compression: hdf5plugin.Zfp | None = None,
    dtype: type = np.float32,
) -> Path:
    """Write a non-square image whose values are `time + 100 i + j`."""
    i, j = np.meshgrid(*map(np.arange, shape), indexing="ij")
    return fake_sw4.write_image(
        directory,
        "surf_mag",
        "mag",
        cycle,
        time,
        time + 100.0 * i + j,
        SPACING,
        compression,
        dtype,
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    ("compression", "tolerance"),
    [
        (hdf5plugin.Zfp(reversible=True), 0.0),
        (hdf5plugin.Zfp(accuracy=1e-3), 1e-3),
        (hdf5plugin.Zfp(rate=16), 1.0),
    ],
)
def test_compressed_image_reads_in_sw4_layout(
    tmp_path: Path, dtype: type, compression: hdf5plugin.Zfp, tolerance: float
) -> None:
    """A ZFP `patch0` of shape (nj, ni) comes back as `(ni, nj)` float32,
    oriented as the uncompressed `patches` are, to within ZFP's error."""
    (tmp_path / "plain").mkdir()
    plain = _write_grid(tmp_path / "plain", 1, 0.5)
    path = _write_grid(tmp_path, 1, 0.5, compression=compression, dtype=dtype)
    with h5py.File(path, "r") as handle:
        assert "patches" not in handle
        assert handle["patch0"].shape == (23, 37)
        assert handle["patch0"].chunks is not None
        assert handle["patch0"].id.get_create_plist().get_filter(0)[0] == 32013
    image = sw4_images.read_image(path)
    expected = sw4_images.read_image(plain)
    assert image.values.dtype == np.float32
    assert image.values.shape == (37, 23)
    assert image.time == 0.5
    assert image.grid_size == SPACING
    assert image.values[30, 4] == pytest.approx(3004.5, abs=tolerance)
    np.testing.assert_allclose(image.values, expected.values, rtol=0, atol=tolerance)
    assert sw4_images.read_image_time(path) == 0.5
    assert sw4_images.read_image_shape(path) == (37, 23)


@pytest.mark.parametrize(
    "name",
    [
        "topo.cycle=00.z=0.topo.sw4img.h5",
        "surf_mag.cycle=04.z=0.mag.sw4img.h5",
        "surf_hmax.cycle=16.z=0.hmax.sw4img.h5",
        "lat.cycle=00.z=0.lat.sw4img.h5",
    ],
)
def test_sw4_images_read_identically_once_compressed(tmp_path: Path, name: str) -> None:
    """SW4's own images, rewritten losslessly in the compressed layout (patches
    reshaped to (nj, ni) in C order), read exactly as the originals."""
    original = sw4_images.read_image(DATA / name)
    compressed = sw4_images.read_image(
        fake_sw4.compress_image(DATA / name, tmp_path / name)
    )
    assert compressed.time == original.time
    assert compressed.grid_size == original.grid_size
    np.testing.assert_array_equal(compressed.values, original.values)


def test_compressed_topography_keeps_sw4_orientation(tmp_path: Path) -> None:
    """The hill stays at (i, j) = (14, 33) on the non-square 41 x 51 grid."""
    name = "topo.cycle=00.z=0.topo.sw4img.h5"
    path = fake_sw4.compress_image(
        DATA / name, tmp_path / name, hdf5plugin.Zfp(accuracy=0.1)
    )
    topo = sw4_images.read_image(path)
    assert topo.values.shape == (41, 51)
    i, j = np.unravel_index(np.argmax(topo.values), topo.values.shape)
    assert (i, j) == (14, 33)
    assert topo.values[i, j] == pytest.approx(1000.0, rel=1e-3)


def test_unavailable_filter_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the ZFP filter, the error says so instead of HDF5's own."""
    path = _write_grid(tmp_path, 1, 0.0, compression=hdf5plugin.Zfp(accuracy=1e-3))
    monkeypatch.setattr(h5py.h5z, "filter_avail", lambda code: code != 32013)
    with pytest.raises(OSError, match=r"compressed with H5Z-ZFP \(filter id 32013\)"):
        sw4_images.read_image(path)
    assert sw4_images.read_image_time(path) == 0.0


def test_image_without_values_is_rejected(tmp_path: Path) -> None:
    """A file with neither layout's values, or a mis-shaped patch, is refused."""
    path = _write_grid(tmp_path, 1, 0.0, shape=(3, 4))
    with h5py.File(path, "r+") as handle:
        del handle["patches"]
    with pytest.raises(ValueError, match="neither `patches` nor `patch0`"):
        sw4_images.read_image(path)
    with h5py.File(path, "r+") as handle:
        handle.create_dataset("patch0", data=np.zeros((3, 4), np.float32))
    with pytest.raises(ValueError, match=r"patch0 is \(3, 4\), not \(nj, ni\)"):
        sw4_images.read_image(path)


def test_image_sequence_over_compressed_images(tmp_path: Path) -> None:
    """Sequences interpolate and take the peak of compressed images as of
    uncompressed ones, and mixed layouts in one sequence read alike."""
    zfp = hdf5plugin.Zfp(reversible=True)
    paths = [
        _write_grid(
            tmp_path, cycle, 0.1 * cycle, compression=zfp if cycle % 2 else None
        )
        for cycle in range(6)
    ]
    sequence = sw4_images.ImageSequence(paths)
    base = sw4_images.read_image(paths[0]).values
    np.testing.assert_allclose(sequence.at(0.25), base + 0.25, rtol=1e-6)
    np.testing.assert_allclose(sequence.maximum(), base + 0.5, rtol=1e-6)


def test_image_sequence_takes_known_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Given the times, a sequence opens no image until it needs its values."""
    paths = [_write_ramp(tmp_path, cycle, float(cycle)) for cycle in range(3)]
    times = sw4_images.ImageSequence(paths).times.tolist()

    def no_time(path: Path) -> float:
        raise AssertionError(f"{path} was opened for its time")

    monkeypatch.setattr(sw4_images, "read_image_time", no_time)
    sequence = sw4_images.ImageSequence(paths[::-1], times[::-1])
    assert sequence.paths == paths
    np.testing.assert_allclose(sequence.times, times)
    with pytest.raises(ValueError, match="one time per image"):
        sw4_images.ImageSequence(paths, times[:2])


def test_image_sequence_maximum_in_workers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The peak over many images, split across worker processes, matches the
    peak read in this process."""
    rng = np.random.default_rng(1)
    paths = [
        fake_sw4.write_image(
            tmp_path,
            "surf_mag",
            "mag",
            cycle,
            0.1 * cycle,
            rng.random((9, 7)),
            SPACING,
            hdf5plugin.Zfp(reversible=True),
        )
        for cycle in range(7)
    ]
    sequence = sw4_images.ImageSequence(paths)
    serial = sequence.maximum()
    monkeypatch.setattr(sw4_images, "MAXIMUM_IMAGES_PER_WORKER", 2)
    np.testing.assert_array_equal(sequence.maximum(workers=3), serial)
    expected = np.max([sw4_images.read_image(path).values for path in paths], axis=0)
    np.testing.assert_array_equal(serial, expected)


def test_unknown_unavailable_filter_is_named_by_id(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A missing filter SW4 is not known to use is named by its id, and the
    error names the file and says how to get the filter."""
    path = _write_grid(tmp_path, 1, 0.0, shape=(3, 4))
    with h5py.File(path, "r+") as handle:
        values = handle["patches"][:].reshape((4, 3))
        del handle["patches"]
        handle.create_dataset("patch0", data=values, chunks=True, compression="gzip")
    monkeypatch.setattr(h5py.h5z, "filter_avail", lambda code: code != 1)
    with pytest.raises(OSError) as error:
        sw4_images.read_image(path)
    assert str(error.value) == (
        f"{path} is compressed with HDF5 filter 1 (filter id 1), which this"
        " HDF5 cannot decompress. Install hdf5plugin with that filter, or"
        " set HDF5_PLUGIN_PATH to a directory holding it."
    )


def test_image_sequence_with_mismatched_times_message(tmp_path: Path) -> None:
    """Too many times for the images is refused with the exact reason."""
    paths = [_write_ramp(tmp_path, cycle, float(cycle)) for cycle in range(2)]
    with pytest.raises(
        ValueError, match=r"^An image sequence needs one time per image\.$"
    ):
        sw4_images.ImageSequence(paths, [0.0, 1.0, 2.0])


def test_image_sequence_times_are_float64(tmp_path: Path) -> None:
    """Known times given as integers are kept as float64 seconds."""
    paths = [_write_ramp(tmp_path, cycle, float(cycle)) for cycle in range(3)]
    sequence = sw4_images.ImageSequence(paths, [2, 0, 1])
    assert sequence.times.dtype == np.float64
    np.testing.assert_array_equal(sequence.times, [0.0, 1.0, 2.0])
    assert sequence.paths == [paths[1], paths[2], paths[0]]


def test_image_sequence_at_a_repeated_first_time(tmp_path: Path) -> None:
    """When the first two images share a time, sampling at (or before) it
    gives the first image rather than dividing by a zero time step."""
    paths = [
        _write_ramp(tmp_path, cycle, time) for cycle, time in enumerate((0.0, 0.0, 1.0))
    ]
    # Distinguish the two images at t = 0 by their values.
    with h5py.File(paths[1], "r+") as handle:
        handle["patches"][...] = handle["patches"][...] + 5.0
    sequence = sw4_images.ImageSequence(paths)
    first = sw4_images.read_image(paths[0]).values
    for time in (0.0, -1.0):
        sample = sequence.at(time)
        assert np.all(np.isfinite(sample))
        np.testing.assert_array_equal(sample, first)


class _InProcessPool:
    """A stand-in for a process pool that runs work here and records its size."""

    sizes: ClassVar[list[int]] = []
    parts: ClassVar[list[list[Path]]] = []

    def __init__(self, processes: int) -> None:
        assert isinstance(processes, int)
        self.sizes.append(processes)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def imap_unordered(
        self,
        function: Callable[[Sequence[Path]], npt.NDArray[np.float32]],
        parts: Iterable[Sequence[Path]],
    ) -> Iterator[npt.NDArray[np.float32]]:
        for part in parts:
            self.parts.append(list(part))
            yield function(part)


class _InProcessContext:
    Pool = _InProcessPool


@pytest.fixture
def in_process_pool(monkeypatch: pytest.MonkeyPatch) -> type[_InProcessPool]:
    """Replace the worker pool with one that records its size and parts."""
    _InProcessPool.sizes = []
    _InProcessPool.parts = []
    monkeypatch.setattr(sw4_images, "get_context", lambda method: _InProcessContext)
    return _InProcessPool


def test_image_sequence_maximum_worker_count(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    in_process_pool: type[_InProcessPool],
) -> None:
    """By default, and when there are too few images per worker, the maximum
    is read here; otherwise images are split evenly over whole workers."""
    rng = np.random.default_rng(2)
    paths = [
        fake_sw4.write_image(
            tmp_path, "surf_mag", "mag", cycle, 0.1 * cycle, rng.random((4, 5)), SPACING
        )
        for cycle in range(5)
    ]
    expected = np.max([sw4_images.read_image(path).values for path in paths], axis=0)
    sequence = sw4_images.ImageSequence(paths)
    monkeypatch.setattr(sw4_images, "MAXIMUM_IMAGES_PER_WORKER", 1)

    # The default, and an explicit 1, read in this process.
    np.testing.assert_array_equal(sequence.maximum(), expected)
    np.testing.assert_array_equal(sequence.maximum(workers=1), expected)
    assert in_process_pool.sizes == []

    # 3 images do not fill two workers at 2 images each: read here.
    monkeypatch.setattr(sw4_images, "MAXIMUM_IMAGES_PER_WORKER", 2)
    short = sw4_images.ImageSequence(paths[:3])
    np.testing.assert_array_equal(
        short.maximum(workers=4),
        np.max([sw4_images.read_image(p).values for p in paths[:3]], axis=0),
    )
    assert in_process_pool.sizes == []

    # 5 images at 2 per worker make 2 workers, not 2.5, nor the 3 asked for.
    np.testing.assert_array_equal(sequence.maximum(workers=3), expected)
    assert in_process_pool.sizes == [2]
    assert in_process_pool.parts == [paths[:2], paths[2:]]
