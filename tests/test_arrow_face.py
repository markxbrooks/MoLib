#!/usr/bin/env python3
"""That an :class:`ArrowFace` owns the arrays it was built from.

:func:`_as_vec3_f64` reshapes rather than copies an array that is already
``float64`` of shape ``(3,)``, and a reshape is a view. A face built straight
from one therefore shared memory with whatever the caller still held, and
changed under it. An identity check does not reveal that - the view is a
separate Python object over the same buffer - so these assert on the values.

Note what ``frozen`` would and would not have bought here: a frozen dataclass
blocks ``face.center = ...`` and does nothing about ``face.center[0] = ...``.
Only ``setflags(write=False)`` protects the contents, which this type does not
do; copying on the way in is what keeps the two sides independent.
"""

import numpy as np
import pytest
from picogl.core.coordinate import Coordinate3D

from molib.calc.geometry.smoothing import ArrowFace
from molib.calc.math.vector import Vector3
from molib.core.vectorlike import Vector3Like
from molib.pdb.molscript.point import Point3D

#: A centre and a normal with no coincidental zeros, so a leak is visible.
CENTER = (1.0, 2.0, 3.0)
NORMAL = (0.0, 0.0, 1.0)

#: A value no fixture uses, so finding it means something leaked.
INTRUDER = 99.0


def face() -> ArrowFace:
    """Build a face from fresh arrays.

    :return: A face at :data:`CENTER` facing :data:`NORMAL`
    """
    return ArrowFace.from_coords(np.array(CENTER), np.array(NORMAL))


# {{{ construction


@pytest.mark.parametrize(
    "center",
    (
        np.array(CENTER),
        np.array(CENTER, dtype=np.float32),
        np.array([CENTER]),
        list(CENTER),
        Coordinate3D(*CENTER),
    ),
    ids=("float64", "float32", "nested", "list", "coordinate3d"),
)
def test_a_face_is_built_from_anything_vector_like(center) -> None:
    """Each accepted form arrives as one float64 vector of three."""
    built = ArrowFace.from_coords(center, np.array(NORMAL))

    assert built.center.shape == (3,)
    assert built.center.dtype == np.float64
    assert built.center == pytest.approx(CENTER)


def test_from_coords_is_callable_without_an_instance() -> None:
    """It is a classmethod, which is the point of naming it that way."""
    assert ArrowFace.from_coords(np.array(CENTER), np.array(NORMAL)).center == (
        pytest.approx(CENTER)
    )


# }}}
# {{{ ownership, which is the regression


def test_changing_the_caller_s_centre_does_not_change_the_face() -> None:
    """The regression: a reshape view shared the caller's buffer."""
    source = np.array(CENTER)
    built = ArrowFace.from_coords(source, np.array(NORMAL))

    source[0] = INTRUDER

    assert built.center == pytest.approx(CENTER)


def test_changing_the_caller_s_normal_does_not_change_the_face() -> None:
    """Both arrays go through the same coercion, so both are checked."""
    source = np.array(NORMAL)
    built = ArrowFace.from_coords(np.array(CENTER), source)

    source[0] = INTRUDER

    assert built.normal == pytest.approx(NORMAL)


def test_changing_the_face_s_centre_does_not_change_the_caller() -> None:
    """Sharing a buffer leaks both ways, so both ways are checked."""
    source = np.array(CENTER)
    built = ArrowFace.from_coords(source, np.array(NORMAL))

    built.center[0] = INTRUDER

    assert source == pytest.approx(CENTER)


def test_changing_the_face_s_normal_does_not_change_the_caller() -> None:
    """As above, for the normal."""
    source = np.array(NORMAL)
    built = ArrowFace.from_coords(np.array(CENTER), source)

    built.normal[0] = INTRUDER

    assert source == pytest.approx(NORMAL)


# }}}
# {{{ deriving a face


def test_with_normal_keeps_the_centre_and_takes_the_normal() -> None:
    """What a smoothing step returns."""
    derived = face().with_normal(np.array([1.0, 0.0, 0.0]))

    assert derived.center == pytest.approx(CENTER)
    assert derived.normal == pytest.approx((1.0, 0.0, 0.0))


def test_with_normal_leaves_the_face_it_came_from_alone() -> None:
    """Keeping the original is the reason to derive rather than mutate."""
    original = face()

    derived = original.with_normal(np.array([1.0, 0.0, 0.0]))
    derived.center[1] = INTRUDER

    assert original.center == pytest.approx(CENTER)
    assert original.normal == pytest.approx(NORMAL)


def test_a_derived_face_owns_the_normal_it_was_given() -> None:
    """The same copy-on-the-way-in rule as :meth:`from_coords`."""
    incoming = np.array([1.0, 0.0, 0.0])

    derived = face().with_normal(incoming)
    incoming[0] = INTRUDER

    assert derived.normal == pytest.approx((1.0, 0.0, 0.0))


# }}}


class TestEveryPointShapeIsAccepted:
    """That a face can be built from any of the point types callers hold.

    The classes below share no base: ``Point3D`` comes from the molscript
    reader, ``Vector3`` from the maths package, ``Coordinate3D`` from PicoGL,
    and ElMo's ``Vec3View`` is a write-through proxy over a quad segment. Only
    the three components are common to them, so the coercion has to branch on
    that and nothing narrower.
    """

    def test_a_molscript_point_is_accepted(self) -> None:
        """That ``Point3D``, what the strand tests hold, converts."""
        face = ArrowFace.from_coords(
            Point3D(1.0, 2.0, 3.0),
            Point3D(0.0, 0.0, 1.0),
        )

        assert face.center == pytest.approx([1.0, 2.0, 3.0])
        assert face.normal == pytest.approx([0.0, 0.0, 1.0])

    def test_a_maths_vector_is_accepted(self) -> None:
        """That ``Vector3``, what the geometry package hands around, converts."""
        face = ArrowFace.from_coords(
            Vector3(4.0, 5.0, 6.0),
            Vector3(0.0, 1.0, 0.0),
        )

        assert face.center == pytest.approx([4.0, 5.0, 6.0])
        assert face.normal == pytest.approx([0.0, 1.0, 0.0])

    def test_a_proxy_with_only_the_three_components_is_accepted(self) -> None:
        """That a bare x/y/z proxy converts, as ElMo's ``Vec3View`` is.

        Deliberately a subclass of nothing this module imports: carrying the
        components is the whole requirement.
        """

        class Proxy:
            """Stands in for a write-through view over a quad segment."""

            def __init__(self, x: float, y: float, z: float) -> None:
                self.x = x
                self.y = y
                self.z = z

        face = ArrowFace.from_coords(
            Proxy(7.0, 8.0, 9.0),
            Proxy(1.0, 0.0, 0.0),
        )

        assert face.center == pytest.approx([7.0, 8.0, 9.0])
        assert face.normal == pytest.approx([1.0, 0.0, 0.0])

    def test_point_likeness_is_decided_by_the_components(self) -> None:
        """That the protocol admits anything with x/y/z and nothing else.

        This one holds whichever class the coercion branches on; it pins the
        protocol's own membership rule, which the branch then relies on.
        """

        class Proxy:
            """A point-like object sharing no base with the real types."""

            def __init__(self) -> None:
                self.x = 0.0
                self.y = 0.0
                self.z = 1.0

        assert isinstance(Proxy(), Vector3Like)
        assert isinstance(Coordinate3D(0.0, 0.0, 1.0), Vector3Like)
        assert not isinstance(np.array([0.0, 0.0, 1.0]), Vector3Like)
        assert not isinstance((0.0, 0.0, 1.0), Vector3Like)
