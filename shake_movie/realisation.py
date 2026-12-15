"""The few parts of a workflow realisation a shake movie needs.

Realisations are read as plain JSON (format version 1, see
`ucgmsim/workflow`'s `realisations.py`) so this package does not depend on
the workflow.
"""

import dataclasses
import datetime
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
from pyproj import Transformer

from shake_movie.region import NEW_ZEALAND, NZTM, Region, check_crs, find_region


def moment_magnitude(magnitudes: list[float]) -> float:
    """Combine per-fault moment magnitudes into one.

    Parameters
    ----------
    magnitudes : list[float]
        Moment magnitude of each fault.

    Returns
    -------
    float
        The magnitude of the summed moment.
    """
    moment = sum(10 ** (1.5 * magnitude) for magnitude in magnitudes)
    return float(np.log10(moment) / 1.5)


@dataclasses.dataclass(frozen=True)
class Realisation:
    """What a shake movie reads from a realisation."""

    name: str
    """The realisation's name."""
    magnitude: float
    """Moment magnitude of the whole rupture."""
    domain: npt.NDArray[np.float64]
    """Map corners of the simulated domain (inside SW4's sponge), `(4, 2)`."""
    coastline: Path | None
    """The coastline the velocity model was built with, if it names one."""
    crs: str = NZTM
    """The map's projection: the domain's."""
    region: Region = NEW_ZEALAND
    """The part of the world the domain is in."""
    event_time: datetime.datetime | None = None
    """When the earthquake happened, if the realisation says."""

    @classmethod
    def read(cls, path: Path) -> "Realisation":
        """Read a realisation file.

        Parameters
        ----------
        path : Path
            The realisation JSON file.

        Returns
        -------
        Realisation
            The parts of the realisation the movie needs.

        Raises
        ------
        ValueError
            If the domain is in no known region, or its CRS is missing or for
            another part of the world, or the event time has no UTC offset.
        """
        config = json.loads(path.read_text())
        corners = config["domain"]["domain"]
        longitudes = np.array([corner["longitude"] for corner in corners])
        # Keep the corners together where the domain crosses the antimeridian.
        longitudes = longitudes[0] + (longitudes - longitudes[0] + 180) % 360 - 180
        latitudes = [corner["latitude"] for corner in corners]
        centre = float(np.mean(longitudes)), float(np.mean(latitudes))
        region = find_region(*centre)
        crs = config["domain"].get("crs")
        if crs is None:
            # As the workflow reads it, which is only right in New Zealand.
            if region is not NEW_ZEALAND:
                raise ValueError(
                    f"{path} has no domain.crs, which would make it {NZTM}, but its"
                    f" domain is in {region.name}."
                )
            crs = NZTM
        check_crs(crs, *centre)
        to_map = Transformer.from_crs("EPSG:4326", crs, always_xy=True)
        easting, northing = to_map.transform(longitudes, latitudes)
        event_time = config["metadata"].get("event_time")
        if event_time is not None:
            event_time = datetime.datetime.fromisoformat(event_time)
            if event_time.tzinfo is None:
                raise ValueError(f"{path}'s event_time has no UTC offset.")
        coastline = next(
            (
                Path(layer["coastline"])
                for layer in config.get("nzcvm", {}).get("layers", [])
                if layer.get("type") == "coastline" and "coastline" in layer
            ),
            None,
        )
        return cls(
            name=config["metadata"]["name"],
            magnitude=moment_magnitude(
                list(config["magnitudes"]["magnitudes"].values())
            ),
            domain=np.column_stack([easting, northing]),
            coastline=coastline,
            crs=crs,
            region=region,
            event_time=event_time,
        )
