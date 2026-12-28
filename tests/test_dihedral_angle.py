#!/usr/bin/env python3
"""The sign convention of :func:`dihedral_angle`.

A torsion that is 180 degrees out still looks plausible - it stays in range,
and both ends of the scale are real conformations - so only a reference value
catches it. These cases are chosen so the right answer can be read off by
hand, and so that a missing negation on the first bond vector fails loudly.
"""

import numpy as np
import pytest

from molib.calc.geometry.angle import dihedral_angle

#: Tolerance in degrees; the calculation is exact to far better than this.
TOLERANCE_DEG = 1e-6


def degrees(p0, p1, p2, p3) -> float:
    """Measure a torsion in degrees.

    :param p0: First point
    :param p1: Second point, on the central bond
    :param p2: Third point, on the central bond
    :param p3: Fourth point
    :return: Torsion in degrees
    """
    points = [np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3)]

    return float(np.degrees(dihedral_angle(*points)))


def test_cis_arrangement_is_zero() -> None:
    """Both outer points on the same side means no torsion."""
    angle = degrees((0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0))

    assert angle == pytest.approx(0.0, abs=TOLERANCE_DEG)


def test_trans_arrangement_is_a_half_turn() -> None:
    """Outer points on opposite sides of the central bond."""
    angle = abs(
        degrees((0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, -1.0, 0.0))
    )

    assert angle == pytest.approx(180.0, abs=TOLERANCE_DEG)


def test_quarter_turn_is_signed_by_the_right_hand_rule() -> None:
    """A positive torsion turns clockwise looking along p1 to p2.

    This is the case that a missing negation on the first bond vector gets
    wrong: it reports -90 degrees here.
    """
    angle = degrees((0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0))

    assert angle == pytest.approx(90.0, abs=TOLERANCE_DEG)


def test_reversing_the_outer_points_flips_the_sign() -> None:
    """Reading the same torsion backwards negates it."""
    forward = degrees(
        (0.0, 1.0, 0.0), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 0.0, 1.0)
    )
    backward = degrees(
        (1.0, 0.0, 1.0), (1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    )

    assert forward == pytest.approx(backward, abs=TOLERANCE_DEG)


#: CA-CA-CA-CA pseudo-torsion of an ideal right-handed alpha helix, degrees.
HELIX_CA_TORSION_DEG = 50.0


@pytest.mark.parametrize("handedness, expected", [(1.0, 50.0), (-1.0, -50.0)])
def test_helix_handedness_is_read_from_the_torsion_sign(
    handedness: float, expected: float
) -> None:
    """The case the sign error got wrong in practice.

    Four consecutive alpha carbons of an ideal right-handed alpha helix have a
    pseudo-torsion near +50 degrees; a left-handed helix gives -50. Reading
    that sign backwards swaps the two, so a helix is reported with the wrong
    hand. This is a different quantity from the phi backbone torsion, which is
    near -57 degrees for the same helix.

    :param handedness: ``1.0`` for a right-handed helix, ``-1.0`` for left
    :param expected: Torsion the helix should report, in degrees
    """
    rise, turn, radius = 1.5, np.radians(100.0), 2.3
    backbone = [
        (
            radius * np.cos(handedness * index * turn),
            radius * np.sin(handedness * index * turn),
            index * rise,
        )
        for index in range(4)
    ]

    angle = degrees(*backbone)

    assert angle == pytest.approx(expected, abs=1.0)


def test_degenerate_points_do_not_raise() -> None:
    """Collinear input has no torsion to report, and must not explode."""
    angle = degrees((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (2.0, 0.0, 0.0), (3.0, 0.0, 0.0))

    assert angle == pytest.approx(0.0, abs=TOLERANCE_DEG)
