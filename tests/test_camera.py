"""Tests for the automatic camera."""

from dataclasses import astuple

import numpy as np
import numpy.typing as npt
import pytest

from shake_movie import camera
from shake_movie.scene import Rupture, Town

DOMAIN = np.array(
    [[1.40e6, 5.10e6], [1.70e6, 5.10e6], [1.70e6, 5.35e6], [1.40e6, 5.35e6]]
)
FAULT = np.column_stack([np.linspace(1.50e6, 1.60e6, 50), np.full(50, 5.25e6)])


def rupture() -> Rupture:
    """An east-west fault rupturing eastward at 2.8 km/s."""
    start = np.hypot(*(FAULT - FAULT[0]).T) / 2800.0
    return Rupture([(FAULT, start)], FAULT[0].copy(), float(start[-1]))


def felt(time: float) -> npt.NDArray[np.float64]:
    """Shaking spreading from the epicentre at 3 km/s."""
    radius = 3000.0 * time
    angle = np.linspace(0, 2 * np.pi, 64)
    return FAULT[0] + radius * np.column_stack([np.cos(angle), np.sin(angle)])


@pytest.fixture
def path() -> camera.CameraPath:
    """The camera for the test rupture."""
    towns = [Town("South", 100_000, 1.55e6, 5.15e6)]
    return camera.plan_camera(rupture(), DOMAIN, towns, felt, 60.0, 16 / 9)


def test_camera_glides_frame_to_frame(path: camera.CameraPath) -> None:
    """At 30 fps the camera pulls back smoothly: no holding then jumping at
    the 0.5 s planning interval (the stutter in the first preview)."""
    times = np.arange(0.0, 60.0, 1 / 30)
    log_distance = np.log([path.at(t).distance for t in times])
    step = np.diff(log_distance)
    assert np.all(step >= -1e-12), "the camera only pulls back"
    assert np.abs(np.diff(step)).max() < 0.05 * step.max()
    for name in ("easting", "northing", "pitch"):
        values = np.array([getattr(path.at(t), name) for t in times])
        jumps = np.abs(np.diff(values, 2))
        assert jumps.max() < 0.05 * np.abs(np.diff(values)).max() + 1e-9


def test_camera_ends_on_the_whole_domain(path: camera.CameraPath) -> None:
    """By the end the camera has pulled back to take in the domain."""
    assert path.at(60.0).distance == pytest.approx(path.domain_shot.distance, rel=0.02)
    assert path.at(0.0).distance < 0.5 * path.domain_shot.distance
    assert (
        camera.PITCH_TIGHT
        <= path.at(0.0).pitch
        < path.at(60.0).pitch
        <= camera.PITCH_WIDE + 1e-9
    )


def test_camera_stands_where_people_live() -> None:
    """The camera looks across the fault from the populated side."""
    south = [Town("South", 100_000, 1.55e6, 5.15e6)]
    north = [Town("North", 100_000, 1.55e6, 5.30e6)]
    assert camera.choose_heading(rupture(), south, DOMAIN) == pytest.approx(
        0.0, abs=1e-6
    )
    # Facing south would put north at the bottom; north stays within 60 degrees of up.
    assert camera.choose_heading(rupture(), north, DOMAIN) in (
        pytest.approx(60.0),
        pytest.approx(300.0),
    )


def plane(
    west: float, east: float, northing: float = 5.25e6, reverse: bool = False
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """An east-west fault plane trace with dummy rupture times."""
    trace = np.column_stack([np.linspace(west, east, 20), np.full(20, northing)])
    return (trace[::-1] if reverse else trace), np.linspace(0, 10, 20)


@pytest.mark.parametrize(
    "planes",
    [
        # The rupture starts on the eastern plane and jumps west.
        [plane(1.55e6, 1.60e6), plane(1.50e6, 1.55e6)],
        # The same with a 2 km step-over between the planes.
        [plane(1.55e6, 1.60e6), plane(1.50e6, 1.55e6, 5.252e6)],
        # A plane listed against the strike of the first.
        [plane(1.50e6, 1.55e6), plane(1.55e6, 1.60e6, reverse=True)],
    ],
)
def test_heading_follows_strike_of_unordered_planes(
    planes: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]],
) -> None:
    """Planes out of order along the fault keep the single-plane heading."""
    multi = Rupture(planes, np.array([1.57e6, 5.25e6]), 10.0)
    south = [Town("South", 100_000, 1.55e6, 5.15e6)]
    north = [Town("North", 100_000, 1.55e6, 5.30e6)]
    single = Rupture([plane(1.50e6, 1.60e6)], np.array([1.55e6, 5.25e6]), 10.0)
    for towns in (south, north):
        assert camera.choose_heading(multi, towns, DOMAIN) == pytest.approx(
            camera.choose_heading(single, towns, DOMAIN)
        )
    path = camera.plan_camera(
        multi, DOMAIN, south, lambda t: np.empty((0, 2)), 10.0, 16 / 9
    )
    assert np.isfinite(path.at(5.0).heading)


def test_point_sources_face_north() -> None:
    """A rupture too short to draw faces north."""
    point = Rupture([(FAULT[:2] * 0 + FAULT[0], np.zeros(2))], FAULT[0].copy(), 0.0)
    assert camera.choose_heading(point, [], DOMAIN) == 0.0


def test_timeline_plays_in_real_time(path: camera.CameraPath) -> None:
    """The simulation plays at 1x between the title and the final map."""
    frames = camera.timeline(path, DOMAIN, 60.0, 30, 16 / 9)
    kinds = [frame.kind for frame in frames]
    assert kinds.count("simulation") == 60 * 30
    assert kinds.index("simulation") == (camera.INTRO + camera.DIVE) * 30
    assert kinds[-1] == "final" and frames[-1].shot.pitch == camera.PITCH_MAP
    assert all(frame.title > 0 for frame in frames if frame.kind == "intro")


def test_blend_takes_the_short_way_round() -> None:
    """Blending headings turns through the smaller angle."""
    a = camera.Shot(0.0, 0.0, 1e3, 40.0, 350.0)
    b = camera.Shot(10.0, 0.0, 1e5, 50.0, 10.0)
    middle = camera.blend(a, b, 0.5)
    assert middle.heading % 360 == pytest.approx(0.0)
    assert middle.distance == pytest.approx(1e4)


def test_blend_eases_every_field_from_a_to_b() -> None:
    """Blending starts on `a`, ends on `b` and passes the smoothstep point
    between them, for shots away from the origin."""
    a = camera.Shot(1.5e6, 5.2e6, 2e3, 40.0, 30.0)
    b = camera.Shot(1.6e6, 5.1e6, 8e3, 60.0, 90.0)
    start, end = camera.blend(a, b, 0.0), camera.blend(a, b, 1.0)
    for name in ("easting", "northing", "distance", "pitch", "heading"):
        assert getattr(start, name) == pytest.approx(getattr(a, name))
        assert getattr(end, name) == pytest.approx(getattr(b, name))
    # Smoothstep at s = 0.25 is 0.15625.
    quarter = camera.blend(a, b, 0.25)
    eased = 0.15625
    assert quarter.easting == pytest.approx(1.5e6 + 1e5 * eased)
    assert quarter.northing == pytest.approx(5.2e6 - 1e5 * eased)
    assert quarter.distance == pytest.approx(2e3 * 4**eased)
    assert quarter.pitch == pytest.approx(40.0 + 20.0 * eased)
    assert quarter.heading == pytest.approx(30.0 + 60.0 * eased)


def test_fit_distance_matches_the_field_of_view() -> None:
    """The distance puts the ground's edges exactly on the frame's edges."""
    half_v = np.radians(camera.VERTICAL_FOV) / 2
    # Width-limited: a wide frame, shallow ground.
    aspect = 2.0
    half_h = np.arctan(np.tan(half_v) * aspect)
    assert camera.fit_distance(1e4, 1.0, 40.0, aspect) == pytest.approx(
        5e3 / np.tan(half_h)
    )
    assert camera.fit_distance(1e4, 1.0, 40.0, aspect) == pytest.approx(
        5e3 / (2 * np.tan(np.radians(15.0)))
    )
    # Depth-limited: narrow width, deep ground seen at 30 degrees.
    assert camera.fit_distance(1.0, 1e4, 30.0, 1.0) == pytest.approx(
        1e4 * 0.5 / 2 / np.tan(np.radians(15.0))
    )
    # Looking straight down, depth counts in full.
    assert camera.fit_distance(1.0, 1e4, 90.0, 1.0) == pytest.approx(
        5e3 / np.tan(np.radians(15.0))
    )


def test_extents_centre_and_size_for_rotated_heading() -> None:
    """The bounding box is measured along the screen's axes and centred on
    the points, away from the origin."""
    points = np.array([[1.5e6, 5.2e6], [1.6e6, 5.2e6], [1.5e6, 5.25e6]])
    centre, width, depth = camera.extents(points, 0.0)
    np.testing.assert_allclose(centre, [1.55e6, 5.225e6])
    assert width == pytest.approx(1e5)
    assert depth == pytest.approx(5e4)
    # Facing east, screen-right is south and into the screen is east.
    centre, width, depth = camera.extents(points, 90.0)
    np.testing.assert_allclose(centre, [1.55e6, 5.225e6])
    assert width == pytest.approx(5e4)
    assert depth == pytest.approx(1e5)


def test_map_shot_frames_the_domain_north_up() -> None:
    """The end card looks straight down, north up, on the whole domain with
    a margin."""
    shot = camera.map_shot(DOMAIN, 16 / 9)
    assert shot.heading == 0.0
    assert shot.pitch == camera.PITCH_MAP
    centre = (DOMAIN.min(axis=0) + DOMAIN.max(axis=0)) / 2
    assert shot.easting == pytest.approx(centre[0])
    assert shot.northing == pytest.approx(centre[1])
    assert shot.distance == pytest.approx(
        camera.fit_distance(300e3 * 1.08, 250e3 * 1.12, camera.PITCH_MAP, 16 / 9)
    )


def test_timeline_pulls_up_to_the_map_and_holds(path: camera.CameraPath) -> None:
    """After the simulation the camera tilts up from where it ended to the
    map while the shaking turns into the strongest shaking map, then holds."""
    frames = camera.timeline(path, DOMAIN, 60.0, 30, 16 / 9)
    pull_up = [frame for frame in frames if frame.kind == "pull_up"]
    final = [frame for frame in frames if frame.kind == "final"]
    assert len(pull_up) == round(camera.PULL_UP * 30)
    assert len(final) == round(camera.HOLD * 30)
    kinds = [frame.kind for frame in frames]
    assert kinds[-len(final) - len(pull_up) :] == ["pull_up"] * len(pull_up) + [
        "final"
    ] * len(final)

    assert pull_up[0].shot == path.at(60.0)
    peak = np.array([frame.peak for frame in pull_up])
    assert peak[0] == 0.0
    assert np.all(np.diff(peak) > 0)
    assert peak[-1] < 1.0
    s = np.arange(len(pull_up)) / len(pull_up)
    np.testing.assert_allclose(peak, s * s * (3 - 2 * s))

    map_shot = camera.map_shot(DOMAIN, 16 / 9)
    assert all(frame.peak == 1.0 for frame in final)
    assert all(frame.shot == map_shot for frame in final)
    assert all(frame.time == 60.0 for frame in pull_up + final)


def test_intro_title_fades_in_and_out(path: camera.CameraPath) -> None:
    """The title fades in from almost nothing, holds, fades out before the
    dive, and is gone during the dive."""
    frames = camera.timeline(path, DOMAIN, 60.0, 30, 16 / 9)
    intro = [frame.title for frame in frames if frame.kind == "intro"]
    dive = [frame.title for frame in frames if frame.kind == "dive"]
    assert intro[0] == pytest.approx(0.01)
    assert intro[len(intro) // 2] == 1.0
    assert intro[-1] < 0.1
    assert dive and all(title == 0.0 for title in dive)


def test_heading_weights_planes_by_length_along_oblique_strike() -> None:
    """Each plane counts by its full end-to-end length, whatever its number
    of points, and the heading looks squarely across an oblique strike."""
    # A short eastward plane with 3 points and a longer north-east plane with
    # 41 points: the strike is their sum, (50, 0) + (30, 40) km = (80, 40) km.
    east = np.column_stack([np.linspace(1.50e6, 1.55e6, 3), np.full(3, 5.25e6)])
    north_east = np.column_stack(
        [np.linspace(1.55e6, 1.58e6, 41), np.linspace(5.25e6, 5.29e6, 41)]
    )
    oblique = Rupture(
        [(east, np.linspace(0, 5, 3)), (north_east, np.linspace(5, 15, 41))],
        east[0].copy(),
        15.0,
    )
    south = [Town("South", 100_000, 1.55e6, 5.12e6)]
    # From the south-east side the camera faces (-1, 2): 26.57 degrees west
    # of north, perpendicular to the strike.
    expected = np.degrees(np.arctan2(-1.0, 2.0)) % 360.0
    assert camera.choose_heading(oblique, south, DOMAIN) == pytest.approx(expected)


def test_heading_keeps_north_within_sixty_degrees_of_up() -> None:
    """Across a north-south fault the camera would face due east or west; it
    turns back to keep north 60 degrees from screen-up, on either side."""
    trace = np.column_stack([np.full(30, 1.55e6), np.linspace(5.15e6, 5.30e6, 30)])
    north_south = Rupture([(trace, np.linspace(0, 10, 30))], trace[0].copy(), 10.0)
    west = [Town("West", 100_000, 1.45e6, 5.22e6)]
    east = [Town("East", 100_000, 1.65e6, 5.22e6)]
    # From the west the camera looks east (90), clamped to 60.
    assert camera.choose_heading(north_south, west, DOMAIN) == pytest.approx(60.0)
    # From the east it looks west (270 = -90), clamped to -60 = 300.
    assert camera.choose_heading(north_south, east, DOMAIN) == pytest.approx(300.0)


@pytest.mark.parametrize(
    ("towns", "expected"),
    [
        # log10 weights: 5 against 4, so the larger town's side wins.
        (
            [
                Town("South", 100_000, 1.55e6, 5.15e6),
                Town("North", 10_000, 1.55e6, 5.30e6),
            ],
            0.0,
        ),
        # 6 against 2 + 2: one city outweighs two hamlets.
        (
            [
                Town("South", 1_000_000, 1.55e6, 5.15e6),
                Town("North A", 100, 1.52e6, 5.30e6),
                Town("North B", 100, 1.58e6, 5.30e6),
            ],
            0.0,
        ),
        # 6 against 3 + 3 + 3: enough towns outweigh a city.
        (
            [
                Town("South", 1_000_000, 1.55e6, 5.15e6),
                Town("North A", 1_000, 1.52e6, 5.30e6),
                Town("North B", 1_000, 1.55e6, 5.30e6),
                Town("North C", 1_000, 1.58e6, 5.30e6),
            ],
            300.0,
        ),
        # A town outside the domain does not count.
        (
            [
                Town("South", 100_000, 1.55e6, 5.15e6),
                Town("Far north", 10**7, 1.55e6, 5.40e6),
            ],
            0.0,
        ),
    ],
)
def test_heading_weighs_towns_by_log_population(
    towns: list[Town], expected: float
) -> None:
    """Each side of the fault scores the log10 population of its towns in
    the domain, and the camera stands on the higher-scoring side."""
    assert camera.choose_heading(rupture(), towns, DOMAIN) % 360.0 == pytest.approx(
        expected, abs=1e-6
    )


def linear_path() -> camera.CameraPath:
    """A camera path through three samples, linear in every field but
    distance, which is geometric."""
    times = np.array([0.0, 1.0, 2.0])
    return camera.CameraPath(
        times,
        easting=np.array([0.0, 10.0, 20.0]),
        northing=np.array([100.0, 90.0, 80.0]),
        distance=np.array([1e3, 1e4, 1e5]),
        pitch=np.array([40.0, 45.0, 50.0]),
        heading=np.array([-6.0, 0.0, 6.0]),
        domain_shot=camera.Shot(0.0, 0.0, 1e6, camera.PITCH_WIDE, 0.0),
    )


def test_camera_path_interpolates_between_samples() -> None:
    """Between samples the path follows the planned values; distance moves
    geometrically."""
    path = linear_path()
    assert astuple(path.at(0.5)) == pytest.approx(
        (5.0, 95.0, 1e3 * np.sqrt(10.0), 42.5, -3.0)
    )
    assert astuple(path.at(1.5)) == pytest.approx(
        (15.0, 85.0, 1e4 * np.sqrt(10.0), 47.5, 3.0)
    )
    assert astuple(path.at(1.0)) == pytest.approx((10.0, 90.0, 1e4, 45.0, 0.0))


def test_camera_path_clamps_outside_the_planned_span() -> None:
    """Before the first and after the last sample the camera holds still
    rather than extrapolating."""
    path = linear_path()
    assert astuple(path.at(-1.0)) == pytest.approx((0.0, 100.0, 1e3, 40.0, -6.0))
    assert astuple(path.at(3.0)) == pytest.approx((20.0, 80.0, 1e5, 50.0, 6.0))


@pytest.mark.parametrize("aspect", [16 / 9, 0.5])
def test_plan_camera_samples_and_frames_the_domain(aspect: float) -> None:
    """The plan samples every `PLAN_INTERVAL` from 0 to the end, the title
    shot frames the domain with a 5% margin (depth-limited at 16:9,
    width-limited in portrait) and the heading drifts across the run."""
    towns = [Town("South", 100_000, 1.55e6, 5.15e6)]
    path = camera.plan_camera(rupture(), DOMAIN, towns, felt, 20.0, aspect)
    np.testing.assert_allclose(path.times, np.arange(41) * camera.PLAN_INTERVAL)
    shot = path.domain_shot
    assert shot.distance == pytest.approx(
        camera.fit_distance(300e3 * 1.05, 250e3 * 1.05, camera.PITCH_WIDE, aspect)
    )
    assert (shot.easting, shot.northing) == pytest.approx((1.55e6, 5.225e6))
    assert shot.pitch == camera.PITCH_WIDE
    assert shot.heading == pytest.approx(-camera.HEADING_DRIFT / 2)
    assert path.at(0.0).heading == pytest.approx(-camera.HEADING_DRIFT / 2)
    assert path.at(20.0).heading == pytest.approx(camera.HEADING_DRIFT / 2)
