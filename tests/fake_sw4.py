"""Write files in the layout SW4 and the workflow produce, for tests.

The image layout copies SW4's `Image::writeImagePlane_2` (checked against the
real SW4 output in `tests/data/sw4_images`): one patch of `ni * nj` values in
Fortran order, with its metadata stored as one-element datasets. SW4's
compressed layout keeps the metadata but replaces `patches` with one chunked
2-D dataset per patch, `patch0`, of HDF5 shape `(nj, ni)` in C order (the same
values in the same order), compressed with ZFP.
"""

import json
from collections.abc import Mapping
from pathlib import Path

import h5py
import hdf5plugin
import numpy as np
import numpy.typing as npt

MODES = {"topo": 18, "mag": 29, "hmax": 31}
"""SW4's integer codes for the image modes the movie reads."""


def write_image(
    directory: Path,
    prefix: str,
    mode: str,
    cycle: int,
    time: float,
    values: npt.NDArray[np.floating],
    spacing: float,
    compression: Mapping[str, object] | None = None,
    dtype: npt.DTypeLike = np.float32,
) -> Path:
    """Write one SW4 z = 0 image.

    Parameters
    ----------
    directory : Path
        SW4's output directory.
    prefix : str
        The `imagehdf5` command's `file=` prefix.
    mode : str
        The image mode, one of `MODES`.
    cycle : int
        The time step.
    time : float
        Simulation time (s).
    values : np.ndarray
        Image values, `(ni, nj)`.
    spacing : float
        Grid spacing (m).
    compression : Mapping[str, object] | None
        An hdf5plugin filter (e.g. `hdf5plugin.Zfp(accuracy=1e-6)`) to write
        SW4's compressed layout with; None writes the original `patches`.
    dtype : np.dtype
        The values' precision in the file.

    Returns
    -------
    Path
        The written file.
    """
    ni, nj = values.shape
    path = directory / f"{prefix}.cycle={cycle:05d}.z=0.{mode}.sw4img.h5"
    with h5py.File(path, "w") as handle:
        for name, value in {
            "npatch": np.int32(1),
            "plane": np.int32(2),
            "mode": np.int32(MODES[mode]),
            "gridinfo": np.int32(0),
            "ni": np.int32(ni),
            "nj": np.int32(nj),
        }.items():
            handle.create_dataset(name, data=np.array([value]))
        for name, value in {
            "time": time,
            "coordinate": -spacing,
            "grid_size": spacing,
            "zmin": -spacing,
        }.items():
            handle.create_dataset(name, data=np.array([value], dtype=np.float64))
        values = np.asarray(values, dtype=dtype)
        if compression is None:
            handle.create_dataset("patches", data=values.ravel(order="F"))
        else:
            handle.create_dataset(
                "patch0", data=np.ascontiguousarray(values.T), **compression
            )
    return path


def compress_image(
    source: Path,
    destination: Path,
    compression: Mapping[str, object] | None = None,
) -> Path:
    """Rewrite an SW4 image in SW4's compressed layout, as SW4 would write it.

    The header datasets are copied as they are, and `patches` becomes
    `patch0`, its values reshaped to `(nj, ni)` in C order.

    Parameters
    ----------
    source : Path
        An image in the original layout.
    destination : Path
        The image to write.
    compression : Mapping[str, object] | None
        The hdf5plugin filter; lossless ZFP if None.

    Returns
    -------
    Path
        The written file.
    """
    compression = (
        hdf5plugin.Zfp(reversible=True) if compression is None else compression
    )
    with h5py.File(source, "r") as old, h5py.File(destination, "w") as new:
        for name, dataset in old.items():
            if name != "patches":
                new.create_dataset(name, data=dataset[...])
        ni, nj = int(old["ni"][0]), int(old["nj"][0])
        patches = old["patches"][...]
        new.create_dataset(
            "patch0", data=patches.reshape((nj, ni)), chunks=True, **compression
        )
    return destination


def write_srf(
    path: Path,
    planes: list[
        tuple[
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
            npt.NDArray[np.float64],
        ]
    ],
    slip: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]] | None = None,
    dt: float = 0.05,
) -> Path:
    """Write an SW4 `rupturehdf5` SRF with the fields the movie reads.

    Parameters
    ----------
    path : Path
        The SRF HDF5 file.
    planes : list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]
        Per plane: longitude, latitude, depth (km) and rupture time (s), each
        `(ndip, nstk)` with the first row shallowest.
    slip : list[tuple[np.ndarray, np.ndarray]] | None
        Per plane: each point's slip and rise time (s), `(ndip, nstk)`. Each
        point slips in a triangular slip-rate pulse `dt` apart (`SR1`). None
        writes no slip rates, as older SRFs have none.
    dt : float
        Slip-rate sample spacing (s).

    Returns
    -------
    Path
        The written file.
    """
    names = ["LON", "LAT", "DEP", "TINIT"]
    if slip is not None:
        names += ["DT", "SLIP1", "NT1"]
    point_dtype = np.dtype(
        [(name, "<i4" if name == "NT1" else "<f4") for name in names]
    )
    plane_dtype = np.dtype([("NSTK", "<i4"), ("NDIP", "<i4")])
    points = []
    headers = []
    rates = []
    for k, (lon, lat, depth, tinit) in enumerate(planes):
        ndip, nstk = lon.shape
        block = np.zeros(ndip * nstk, dtype=point_dtype)
        for name, values in zip(
            ("LON", "LAT", "DEP", "TINIT"), (lon, lat, depth, tinit), strict=True
        ):
            block[name] = values.ravel()
        if slip is not None:
            amount, rise = (values.ravel() for values in slip[k])
            block["DT"] = dt
            block["SLIP1"] = amount
            for index, (total, duration) in enumerate(zip(amount, rise, strict=True)):
                count = max(2, round(duration / dt)) if total > 0 else 0
                triangle = 1 - np.abs(np.linspace(-1, 1, count)) if count else []
                pulse = np.asarray(triangle, dtype=np.float64)
                if count:
                    pulse *= total / (pulse.sum() * dt)
                block["NT1"][index] = count
                rates.append(pulse)
        points.append(block)
        headers.append((nstk, ndip))
    with h5py.File(path, "w") as handle:
        handle.attrs["PLANE"] = np.array(headers, dtype=plane_dtype)
        handle.create_dataset("POINTS", data=np.concatenate(points))
        if slip is not None:
            handle.create_dataset(
                "SR1", data=np.concatenate([[], *rates]).astype(np.float32)
            )
    return path


def write_realisation(
    path: Path,
    name: str,
    magnitudes: dict[str, float],
    domain: list[tuple[float, float]],
    coastline: Path | None = None,
    metadata: Mapping[str, object] | None = None,
    crs: str | None = None,
) -> Path:
    """Write the parts of a workflow realisation the movie reads.

    Parameters
    ----------
    path : Path
        The realisation JSON file.
    name : str
        Realisation name.
    magnitudes : dict[str, float]
        Moment magnitude of each fault.
    domain : list[tuple[float, float]]
        Domain corners as (latitude, longitude).
    coastline : Path | None
        nzcvm coastline file named in the velocity model's layers.
    metadata : Mapping[str, object] | None
        More of the `metadata` section, such as `event_time`.
    crs : str | None
        The domain's CRS; None leaves it out, as realisations did when they
        were all in New Zealand.

    Returns
    -------
    Path
        The written file.
    """
    layers = (
        []
        if coastline is None
        else [{"type": "coastline", "coastline": str(coastline)}]
    )
    path.write_text(
        json.dumps(
            {
                "metadata": {"name": name, "version": "1", **(metadata or {})},
                "magnitudes": {"magnitudes": magnitudes},
                "domain": {
                    "domain": [
                        {"latitude": lat, "longitude": lon} for lat, lon in domain
                    ],
                    **({} if crs is None else {"crs": crs}),
                },
                "nzcvm": {"layers": layers},
            }
        )
    )
    return path


def write_sw4_input(
    path: Path,
    output_directory: Path,
    srf: Path,
    grid: dict[str, float | str],
) -> Path:
    """Write an SW4 input file with the commands the movie reads.

    Parameters
    ----------
    path : Path
        The SW4 input file.
    output_directory : Path
        SW4's `fileio` path.
    srf : Path
        The SRF.
    grid : dict[str, float | str]
        The `grid` command's parameters.

    Returns
    -------
    Path
        The written file.
    """
    grid_line = " ".join(f"{key}={value}" for key, value in grid.items())
    path.write_text(
        "\n".join(
            [
                f"fileio path={output_directory} verbose=2",
                f"grid {grid_line}",
                f"rupturehdf5 file={srf}",
                "imagehdf5 mode=topo z=0.0 file=topo cycle=0 precision=float",
                "imagehdf5 mode=mag z=0.0 file=surf_mag timeInterval=0.5 precision=float",
                "imagehdf5 mode=hmax z=0.0 file=surf_hmax precision=float",
                "",
            ]
        )
    )
    return path


def write_intensity_measures(
    path: Path,
    latitude: npt.NDArray[np.float64],
    longitude: npt.NDArray[np.float64],
    pgv: npt.NDArray[np.float64],
    supergrid_depth_gp: npt.NDArray[np.float64],
) -> Path:
    """Write the PGV part of `im-calc`'s `intensity_measures.h5`.

    As in the real file (xarray's netCDF4 layout), each intensity measure is
    a group of 1-D datasets over the stations.

    Parameters
    ----------
    path : Path
        The file to write.
    latitude : np.ndarray
        Station latitudes.
    longitude : np.ndarray
        Station longitudes.
    pgv : np.ndarray
        RotD50 peak ground velocity at each station (cm/s).
    supergrid_depth_gp : np.ndarray
        Grid points each station sits inside SW4's absorbing layer.

    Returns
    -------
    Path
        The written file.
    """
    count = len(pgv)
    with h5py.File(path, "w") as handle:
        group = handle.create_group("PGV")
        group.create_dataset(
            "station", data=np.array([f"st{k:05d}" for k in range(count)], dtype="S")
        )
        for name, values in {
            "rotd50": pgv,
            "000": pgv * 1.1,
            "090": pgv * 0.9,
            "latitude": latitude,
            "longitude": longitude,
            "rrup": np.full(count, 10.0),
        }.items():
            group.create_dataset(name, data=np.asarray(values, dtype=np.float64))
        group.create_dataset(
            "supergrid_depth_gp", data=np.asarray(supergrid_depth_gp, dtype=np.float32)
        )
    return path
