#!/usr/bin/env python3
"""That :func:`apply_arrow_dihedral_smoothing` actually smooths.

It once read a sign off the vector between the two face centres while taking
its rotation axis from the cross product of the normals, in the opposite
order. The two disagreed, so whenever a strand ran the other way the function
turned the arrow normal *away* from its neighbour and widened the join it
exists to close - in about half of all cases.

Nothing caught it: the tests of the day passed the same normal twice, which is
the one case where direction cannot be observed, and asserted only the shape
and length of the result. These assert the direction, which is the contract.
"""

import numpy as np
import pytest

from molib.calc.geometry.smoothing import (
    MAX_ARROW_SMOOTHING_STEP,
    ArrowFace,
    apply_arrow_dihedral_smoothing,
)

#: Degrees of slack when comparing angles; the arithmetic is far better.
TOLERANCE_DEG = 1e-6

#: A smoothing factor near the ribbon builder's own 0.95.
STRONG = 0.95


def separation(first: np.ndarray, second: np.ndarray) -> float:
    """Measure the angle between two vectors in degrees.

    :param first: First vector
    :param second: Second vector
    :return: Angle in degrees, 0 to 180
    """
    first = np.asarray(first, dtype=float)
    second = np.asarray(second, dtype=float)
    cosine = np.dot(first, second) / (
        np.linalg.norm(first) * np.linalg.norm(second)
    )

    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def smooth(
    arrow_normal: np.ndarray,
    previous_normal: np.ndarray,
    *,
    connection: np.ndarray = np.array([1.0, 1.0, 0.0]),
    factor: float = STRONG,
) -> np.ndarray:
    """Smooth one normal against another, with the faces a step apart.

    :param arrow_normal: Normal of the arrow face
    :param previous_normal: Normal of the face before it
    :param connection: Offset from the previous face centre to the arrow's
    :param factor: Smoothing factor
    :return: The turned normal
    """
    previous_center = np.array([1.0, 0.0, 0.0])

    return apply_arrow_dihedral_smoothing(
        ArrowFace.from_coords(previous_center + connection, arrow_normal),
        ArrowFace.from_coords(previous_center, previous_normal),
        smoothing_factor=factor,
    )


# {{{ the direction, which is the whole contract


@pytest.mark.parametrize(
    "connection",
    (
        np.array([1.0, 1.0, 0.0]),
        np.array([-1.0, -1.0, 0.0]),
        np.array([0.0, 0.0, 1.0]),
        np.array([0.0, 0.0, -1.0]),
    ),
    ids=("forwards", "backwards", "up", "down"),
)
def test_the_normal_turns_towards_its_neighbour_whichever_way_the_strand_runs(
    connection,
) -> None:
    """Reversing the strand must not reverse the smoothing.

    This is the regression. The old sign came from the connection vector, so
    the two reversed cases turned the normal the wrong way.
    """
    arrow_normal = np.array([1.0, 0.0, 0.0])
    previous_normal = np.array([0.0, 1.0, 0.0])

    turned = smooth(arrow_normal, previous_normal, connection=connection)

    assert separation(turned, previous_normal) < separation(
        arrow_normal, previous_normal
    )


def test_no_pair_of_normals_is_pushed_further_apart() -> None:
    """Over many random pairs, the separation never grows.

    A single hand-picked case can pass while half the sphere fails, which is
    how the defect survived. These sweep from nearly aligned faces to opposed
    ones.
    """
    generator = np.random.default_rng(7)
    regressions: list[float] = []

    for spread in (0.05, 0.35, 1.0, 2.5):
        for _ in range(250):
            previous_normal = generator.normal(size=3)
            previous_normal /= np.linalg.norm(previous_normal)

            arrow_normal = previous_normal + spread * generator.normal(size=3)

            if np.linalg.norm(arrow_normal) < 1e-9:
                continue

            arrow_normal /= np.linalg.norm(arrow_normal)

            turned = smooth(
                arrow_normal,
                previous_normal,
                connection=generator.normal(size=3),
            )
            grew = separation(turned, previous_normal) - separation(
                arrow_normal, previous_normal
            )

            if grew > TOLERANCE_DEG:
                regressions.append(grew)

    assert regressions == []


# }}}
# {{{ how far it turns


def test_a_gentle_join_is_closed_in_proportion_to_the_factor() -> None:
    """Below the cap, the turn is the separation times the factor."""
    arrow_normal = np.array([np.cos(np.radians(8.0)), np.sin(np.radians(8.0)), 0.0])
    previous_normal = np.array([1.0, 0.0, 0.0])

    turned = smooth(arrow_normal, previous_normal, factor=0.5)

    assert separation(turned, previous_normal) == pytest.approx(4.0, abs=1e-5)


def test_a_sharp_join_is_eased_rather_than_snapped_straight() -> None:
    """One call turns by at most the per-call cap."""
    arrow_normal = np.array([1.0, 0.0, 0.0])
    previous_normal = np.array([0.0, 1.0, 0.0])

    turned = smooth(arrow_normal, previous_normal, factor=1.0)
    turn = separation(arrow_normal, turned)

    assert turn == pytest.approx(np.degrees(MAX_ARROW_SMOOTHING_STEP), abs=1e-5)


def test_repeated_calls_converge_on_the_neighbour() -> None:
    """Easing over consecutive segments is what the cap is for."""
    previous_normal = np.array([0.0, 1.0, 0.0])
    normal = np.array([1.0, 0.0, 0.0])
    separations = [separation(normal, previous_normal)]

    for _ in range(12):
        normal = smooth(normal, previous_normal, factor=1.0)
        separations.append(separation(normal, previous_normal))

    assert separations == sorted(separations, reverse=True)
    assert separations[-1] < 1.0


def test_an_already_smooth_join_is_left_exactly_alone() -> None:
    """A settled normal must not drift on being smoothed again.

    ``arccos`` is ill-conditioned near 1: a dot product one rounding error
    short of unity reports about 2e-8 radians rather than zero. Rotating by
    that about the arbitrary fallback axis moved a normal that had already
    converged, so the function was not idempotent at its own fixed point.
    """
    previous_normal = np.array([0.0, 1.0, 0.0])

    turned = smooth(previous_normal, previous_normal, factor=1.0)

    assert turned is not None
    assert separation(turned, previous_normal) == pytest.approx(0.0, abs=1e-12)


def test_a_factor_of_zero_changes_nothing() -> None:
    """The switch that turns smoothing off must turn it off."""
    arrow_normal = np.array([1.0, 0.0, 0.0])

    turned = smooth(arrow_normal, np.array([0.0, 1.0, 0.0]), factor=0.0)

    assert turned == pytest.approx(arrow_normal)


# }}}
# {{{ degenerate geometry


def test_opposed_normals_are_turned_towards_each_other() -> None:
    """At 180 degrees the cross product vanishes and any axis will do.

    The fallback axis is arbitrary, which is harmless only here: every
    rotation of an opposed normal closes the angle.
    """
    for arrow_normal, previous_normal in (
        (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0])),
        (np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0])),
    ):
        turned = smooth(arrow_normal, previous_normal)

        assert separation(turned, previous_normal) == pytest.approx(170.0, abs=1e-5)


def test_coincident_faces_are_left_alone() -> None:
    """With no distance between the faces there is no join to ease."""
    center = np.array([2.0, 1.0, 0.0])
    arrow_normal = np.array([1.0, 0.0, 0.0])

    turned = apply_arrow_dihedral_smoothing(
        ArrowFace.from_coords(center, arrow_normal),
        ArrowFace.from_coords(center, np.array([0.0, 1.0, 0.0])),
        STRONG,
    )

    assert turned == pytest.approx(arrow_normal)


def test_a_zero_normal_comes_back_as_it_went_in() -> None:
    """Nothing to turn, and no axis to turn it about."""
    zero = np.array([0.0, 0.0, 0.0])

    turned = smooth(zero, np.array([0.0, 1.0, 0.0]))

    assert turned == pytest.approx(zero)


def test_the_result_stays_unit_length() -> None:
    """A normal that is not unit length would shade the ribbon wrongly."""
    generator = np.random.default_rng(11)

    for _ in range(50):
        previous_normal = generator.normal(size=3)
        previous_normal /= np.linalg.norm(previous_normal)
        arrow_normal = generator.normal(size=3)
        arrow_normal /= np.linalg.norm(arrow_normal)

        turned = smooth(arrow_normal, previous_normal)

        assert np.linalg.norm(turned) == pytest.approx(1.0, abs=1e-9)


# }}}
