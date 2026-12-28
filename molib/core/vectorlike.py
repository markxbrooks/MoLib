from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class Vector3Like(Protocol):
    """3D point or direction with scalar components (e.g. molib ``Point3D``).

    Runtime-checkable so coercion helpers can branch on it with
    :func:`isinstance` rather than probing for ``x``/``y``/``z`` by hand.
    ``isinstance`` tests only that the three components are present, which is
    all a coercion needs; ``issubclass`` is not available for a protocol
    carrying data members.
    """

    x: float
    y: float
    z: float
