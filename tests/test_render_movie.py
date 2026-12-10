"""Tests for how `render_movie` splits the frames between workers and joins
their segments. Rendering itself is stubbed out, so these need neither
OpenGL nor ffmpeg."""

import itertools
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Self, cast

import numpy as np
import pytest

from shake_movie import palette, render
from shake_movie.camera import Frame, Shot
from shake_movie.scene import Scene

SHOT = Shot(easting=0.0, northing=0.0, distance=1e3, pitch=45.0, heading=0.0)


class _InlinePool:
    """A stand-in process pool running each job in this process."""

    def __init__(self, workers: int) -> None:
        """Remember the pool's size."""
        self.workers = workers

    def __enter__(self) -> Self:
        """Open the pool."""
        return self

    def __exit__(self, *exc: object) -> None:
        """Close the pool."""

    def map(
        self, function: Callable[[render.Job], Path], jobs: list[render.Job]
    ) -> list[Path]:
        """Run `function` on each job in turn."""
        return [function(job) for job in jobs]


class _Context:
    """A stand-in multiprocessing context recording the pools it makes."""

    def __init__(self) -> None:
        """Start with no pools."""
        self.pools: list[_InlinePool] = []

    def Pool(self, workers: int) -> _InlinePool:  # noqa: N802
        """Make a pool of `workers`."""
        self.pools.append(_InlinePool(workers))
        return self.pools[-1]


def _movie(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, frames: int, workers: int, fps: int
) -> tuple[list[render.Job], list[str], _Context]:
    """Render a movie of `frames` frames with rendering stubbed out and
    ffmpeg's join failing, returning the jobs, the segment listing ffmpeg
    was handed and the multiprocessing context."""
    jobs: list[render.Job] = []
    listings: list[str] = []
    context = _Context()

    def segment(job: render.Job) -> Path:
        jobs.append(job)
        return job.output

    def run(command: list[str], check: bool) -> subprocess.CompletedProcess[bytes]:
        listing = Path(command[command.index("-i") + 1])
        listings.append(listing.read_text())
        assert command[-1] == str(tmp_path / "movie.mp4")
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(render.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(render, "render_segment", segment)
    monkeypatch.setattr(render, "get_context", lambda method: context)
    monkeypatch.setattr(render.subprocess, "run", run)
    end_card = render.EndCard(
        pgv=np.zeros(1, np.float32), scale=palette.VelocityScale(1.0), words={}
    )
    with pytest.raises(RuntimeError, match="failed to join the segments"):
        render.render_movie(
            cast(Scene, None),
            [Frame("simulation", float(k), SHOT) for k in range(frames)],
            [],
            1.0,
            end_card,
            render.Settings(width=64, height=36, fps=fps),
            tmp_path / "movie.mp4",
            workers,
        )
    return jobs, listings, context


def test_movie_needs_ffmpeg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Without ffmpeg on the path, rendering stops before any work starts."""
    monkeypatch.setattr(render.shutil, "which", lambda name: None)
    with pytest.raises(RuntimeError, match="ffmpeg is needed"):
        render.render_movie(
            cast(Scene, None),
            [],
            [],
            1.0,
            cast(render.EndCard, None),
            render.Settings(),
            tmp_path / "movie.mp4",
            4,
        )
    assert not (tmp_path / "movie.mp4").exists()


@pytest.mark.parametrize(
    ("frames", "workers", "fps", "bounds"),
    [
        # Each worker gets at least two seconds of frames.
        (100, 8, 10, [0, 20, 40, 60, 80, 100]),
        (100, 2, 10, [0, 50, 100]),
        (101, 3, 10, [0, 34, 67, 101]),
        # Under two seconds, one worker renders the lot.
        (15, 4, 10, [0, 15]),
        (15, 0, 10, [0, 15]),
    ],
)
def test_frames_are_split_into_contiguous_segments_joined_in_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    frames: int,
    workers: int,
    fps: int,
    bounds: list[int],
) -> None:
    """Frames are shared out in contiguous runs, one pool worker per run,
    and the segments are listed for ffmpeg in order; a failed join is
    reported."""
    jobs, listings, context = _movie(monkeypatch, tmp_path, frames, workers, fps)
    assert [pool.workers for pool in context.pools] == [len(bounds) - 1]
    assert [(job.start, job.stop) for job in jobs] == list(itertools.pairwise(bounds))
    assert all(len(job.frames) == frames for job in jobs)
    names = [job.output.name for job in jobs]
    assert names == [f"segment{k:03d}.mp4" for k in range(len(jobs))]
    assert listings == ["".join(f"file '{job.output}'\n" for job in jobs)]
