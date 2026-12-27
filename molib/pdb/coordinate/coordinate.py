"""Cartesian coordinate value objects.

:class:`Coordinate3D` is a value type: immutable, compared by value, and
usable as a dictionary key. Coordinates are plain numbers in Angstroms;
nothing here knows about a particular structure or frame of reference.
"""

import math
import numbers
from dataclasses import dataclass
from typing import Sequence, Tuple

from picogl.core.mixin.vec2 import Vec2Mixin
from picogl.core.mixin.vec3 import Vec3Mixin


def _as_coordinate(value: float, axis: str) -> float:
    """Coerce one component to a finite ``float``.

    Accepts anything registered as a real number, which includes NumPy's
    scalar types - ``numpy.float32`` is not a Python ``float``, so an
    ``isinstance(value, float)`` test would reject coordinates read
    straight out of a structure array.

    :param value: Component to coerce
    :param axis: Component name, for the error message
    :return: The component as a finite ``float``
    :raises TypeError: If *value* is not a real number
    :raises ValueError: If *value* is NaN or infinite
    """
    # ``int``/``float`` covers almost every call, including ``numpy.float64``,
    # and costs a third of an ``isinstance`` against the ``numbers.Real`` ABC.
    # The ABC is consulted only for the types it alone catches, such as
    # ``numpy.float32``, which keeps the common path cheap: this runs once per
    # component, and labels are rebuilt every frame.
    if not isinstance(value, (int, float)) and not isinstance(value, numbers.Real):
        raise TypeError(f"Coordinate {axis} must be a real number, not {value!r}.")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"Coordinate {axis} must be finite, not {number!r}.")
    return number


class Coordinate2D(Vec2Mixin):
    __slots__ = ("x", "y")

    def __init__(self, x: float, y: float) -> None:
        if not all(isinstance(v, (int, float)) for v in (x, y)):
            raise TypeError("Coordinates must be numeric (int or float).")
        self.x = float(x)
        self.y = float(y)


@dataclass(frozen=True, slots=True)
class Coordinate3D(Vec3Mixin):
    """A point in space, in Angstroms.

    Frozen, so it is hashable and safe to hold as a field of another frozen
    dataclass or as a shared constant. Nothing in MoLib, ElMo or PicoGL
    assigns to a component, so immutability costs nothing and removes the
    class of bug where a shared point is moved by one of its holders.

    Components are validated on construction: a coordinate that is not a
    real number, or that is NaN or infinite, is a programming error rather
    than a point to be drawn, so it is refused here instead of propagating
    into geometry.

    :param x: Position along x, in Angstroms
    :param y: Position along y, in Angstroms
    :param z: Position along z, in Angstroms
    """

    x: float
    y: float
    z: float

    def __post_init__(self) -> None:
        """Validate and coerce the three components.

        :return: None
        :raises TypeError: If a component is not a real number
        :raises ValueError: If a component is NaN or infinite
        """
        # ``object.__setattr__`` is how a frozen dataclass normalises its
        # own fields; plain assignment would raise ``FrozenInstanceError``.
        object.__setattr__(self, "x", _as_coordinate(self.x, "x"))
        object.__setattr__(self, "y", _as_coordinate(self.y, "y"))
        object.__setattr__(self, "z", _as_coordinate(self.z, "z"))

    def __iter__(self):
        """Yield ``x``, ``y`` then ``z``, so the point can be unpacked.

        :return: Iterator over the three components
        """
        yield self.x
        yield self.y
        yield self.z

    def to_tuple(self) -> Tuple[float, float, float]:
        """Return the components as a tuple.

        :return: ``(x, y, z)``
        """
        return self.x, self.y, self.z

    @staticmethod
    def origin() -> "Coordinate3D":
        """Return the point at the origin.

        :return: ``Coordinate3D(0.0, 0.0, 0.0)``
        """
        return Coordinate3D(0.0, 0.0, 0.0)

    @classmethod
    def from_array(cls, value: Sequence[float]) -> "Coordinate3D":
        """Build coordinates from a three-component array-like value.

        :param value: Any indexable holding at least three numbers
        :return: The point those numbers describe
        :raises TypeError: If a component is not a real number
        :raises ValueError: If a component is NaN or infinite
        """
        return cls(value[0], value[1], value[2])

    def as_tuple(self) -> tuple[float, float, float]:
        """Return the components as a tuple.

        :return: ``(x, y, z)``
        """
        return (self.x, self.y, self.z)

    def __add__(self, other: "Coordinate3D") -> "Coordinate3D":
        """Add *other* component-wise.

        :param other: Point to add
        :return: A new point; neither operand is changed
        """
        return Coordinate3D(self.x + other.x, self.y + other.y, self.z + other.z)

    def __sub__(self, other: "Coordinate3D") -> "Coordinate3D":
        """Subtract *other* component-wise.

        :param other: Point to subtract
        :return: A new point; neither operand is changed
        """
        return Coordinate3D(self.x - other.x, self.y - other.y, self.z - other.z)

    def scale(self, factor: float) -> "Coordinate3D":
        """Multiply every component by *factor*.

        :param factor: Scale factor
        :return: A new, scaled point
        """
        return Coordinate3D(self.x * factor, self.y * factor, self.z * factor)

    def distance_to(self, other: "Coordinate3D") -> float:
        """Return the Euclidean distance to *other*.

        :param other: Point to measure to
        :return: Distance in Angstroms
        """
        dx, dy, dz = self.x - other.x, self.y - other.y, self.z - other.z
        return math.sqrt(dx * dx + dy * dy + dz * dz)

    def normalize(self) -> "Coordinate3D":
        """Return this point as a unit-length vector.

        A zero-length point has no direction, so it is returned unchanged
        rather than producing NaN components.

        :return: A new point of length 1, or the origin
        """
        length = math.sqrt(self.x**2 + self.y**2 + self.z**2)
        if length == 0:
            return Coordinate3D(0.0, 0.0, 0.0)
        return self.scale(1.0 / length)
