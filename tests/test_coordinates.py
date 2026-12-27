"""Tests for Coordinates."""

import dataclasses

import numpy as np
from unittest import TestCase

from molib.pdb.coordinate.coordinate import Coordinate3D


class CoordinatesTests(TestCase):
    def test_from_array_numpy(self):
        coord = Coordinate3D.from_array(np.array([1.0, 2.0, 3.0]))
        self.assertEqual(coord, Coordinate3D(1.0, 2.0, 3.0))

    def test_from_array_tuple(self):
        coord = Coordinate3D.from_array((4.0, 5.0, 6.0))
        self.assertEqual(coord.as_tuple(), (4.0, 5.0, 6.0))

    def test_from_array_numpy_float32(self):
        """float32 is not a Python float, but it is still a real number."""
        data = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        self.assertEqual(Coordinate3D.from_array(data), Coordinate3D(1.0, 2.0, 3.0))

    def test_repr_names_the_class(self):
        self.assertEqual(
            repr(Coordinate3D(1.0, 2.0, 3.0)), "Coordinate3D(x=1.0, y=2.0, z=3.0)"
        )

    def test_cannot_be_moved_after_construction(self):
        """A point held as a field or a constant must not shift under its holder."""
        coord = Coordinate3D(1.0, 2.0, 3.0)
        with self.assertRaises(dataclasses.FrozenInstanceError):
            coord.x = 99.0
        self.assertEqual(coord.x, 1.0)

    def test_can_be_a_dictionary_key(self):
        """Frozen means hashable, so a point can key a cache or a set."""
        coord = Coordinate3D(1.0, 2.0, 3.0)
        self.assertEqual({coord: "origin-ish"}[Coordinate3D(1.0, 2.0, 3.0)], "origin-ish")
        self.assertEqual(len({coord, Coordinate3D(1.0, 2.0, 3.0)}), 1)

    def test_holding_one_in_a_frozen_dataclass_stays_hashable(self):
        """The reason hashability matters: value types compose."""

        @dataclasses.dataclass(frozen=True)
        class Label:
            text: str
            position: Coordinate3D

        label = Label("CA", Coordinate3D(1.0, 2.0, 3.0))
        self.assertIsNotNone(hash(label))

    def test_rejects_non_finite_components(self):
        """NaN and infinity are programming errors, not places to draw."""
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.assertRaises(ValueError):
                Coordinate3D(bad, 0.0, 0.0)
            with self.assertRaises(ValueError):
                Coordinate3D(0.0, bad, 0.0)
            with self.assertRaises(ValueError):
                Coordinate3D(0.0, 0.0, bad)

    def test_rejects_values_that_are_not_real_numbers(self):
        """A numeric string is still not a number; accepting it hides a bug."""
        for bad in ("1.5", None, [1.0], complex(1, 2)):
            with self.assertRaises(TypeError):
                Coordinate3D(bad, 0.0, 0.0)

    def test_arithmetic_returns_new_points(self):
        """Operators must not mutate either operand now that points are frozen."""
        a = Coordinate3D(1.0, 2.0, 3.0)
        b = Coordinate3D(1.0, 1.0, 1.0)
        self.assertEqual(a + b, Coordinate3D(2.0, 3.0, 4.0))
        self.assertEqual(a - b, Coordinate3D(0.0, 1.0, 2.0))
        self.assertEqual(a.scale(2.0), Coordinate3D(2.0, 4.0, 6.0))
        self.assertEqual(a, Coordinate3D(1.0, 2.0, 3.0))

    def test_a_zero_length_point_normalizes_to_the_origin(self):
        """Dividing by zero here would produce the NaN the type now refuses."""
        self.assertEqual(Coordinate3D(0.0, 0.0, 0.0).normalize(), Coordinate3D.origin())

    def test_unpacks_into_three_components(self):
        self.assertEqual(tuple(Coordinate3D(1.0, 2.0, 3.0)), (1.0, 2.0, 3.0))
