"""CCP4 grids are normalised to XYZ over the cell before anything reads them.

``gemmi.read_ccp4_map`` hands back the grid as the file stores it: ``NC, NR,
NS`` voxels named in ``MAPC, MAPR, MAPS`` order. Spacing is a lattice edge over
the cell *sampling* (``MX, MY, MZ``), so reading it off a stored box that is
smaller than the cell stretches the map by ``M / N`` per axis, and an array in
a permuted order has its spacings permuted with it. Both corrupt the map with
no error, which is why these cases are pinned here.
"""

from __future__ import annotations

import struct
from pathlib import Path

import gemmi
import pytest

from molib.xtal.map.grid import _calculate_proper_grid_spacing
from molib.xtal.map.helper import read_ccp4_map_normalised

#: A monoclinic cell, so a bug in the orthogonalisation cannot hide.
CELL = (63.1, 50.17, 111.07, 90.0, 96.19, 90.0)

#: The cell sampling the synthetic maps are written with.
SAMPLING = (64, 56, 112)


def _full_cell_map() -> gemmi.Ccp4Map:
    """A map covering the whole cell in XYZ order, every voxel 1.0.

    :return: The map, header already updated
    """
    grid = gemmi.FloatGrid(*SAMPLING)
    grid.set_unit_cell(gemmi.UnitCell(*CELL))
    grid.spacegroup = gemmi.SpaceGroup("P 1")
    grid.fill(1.0)
    ccp4 = gemmi.Ccp4Map()
    ccp4.grid = grid
    ccp4.update_ccp4_header()
    return ccp4


def _written(ccp4: gemmi.Ccp4Map, tmp_path: Path, name: str) -> Path:
    """Write *ccp4* and return its path.

    :param ccp4: Map to write
    :param tmp_path: Directory to write into
    :param name: File name
    :return: The written path
    """
    path = tmp_path / name
    ccp4.write_ccp4_map(str(path))
    return path


@pytest.fixture
def cropped_map(tmp_path: Path) -> Path:
    """A map whose stored box is a fraction of the cell along a.

    :param tmp_path: pytest temporary directory
    :return: Path to the written map
    """
    ccp4 = _full_cell_map()
    box = gemmi.FractionalBox()
    box.minimum = gemmi.Fractional(0.0, 0.0, 0.0)
    box.maximum = gemmi.Fractional(0.42, 1.0, 1.0)
    ccp4.set_extent(box)
    return _written(ccp4, tmp_path, "cropped.ccp4")


@pytest.fixture
def permuted_map(tmp_path: Path) -> Path:
    """A full-cell map whose header names the array Y, X, Z.

    Gemmi writes ``MAPC, MAPR, MAPS = 1, 2, 3``, so the words are patched in
    place; its ``AxisOrder`` enum holds only XYZ and ZYX, and reports anything
    else as ``Unknown``.

    :param tmp_path: pytest temporary directory
    :return: Path to the written map
    """
    path = _written(_full_cell_map(), tmp_path, "permuted.ccp4")
    raw = bytearray(path.read_bytes())
    for word, axis in ((17, 2), (18, 1), (19, 3)):
        struct.pack_into("<i", raw, (word - 1) * 4, axis)
    path.write_bytes(bytes(raw))
    return path


def test_a_cropped_box_is_read_with_stretched_spacing(cropped_map: Path) -> None:
    """The unnormalised read is wrong, which is what the fix is for."""
    grid = gemmi.read_ccp4_map(str(cropped_map)).grid

    assert grid.shape[0] < SAMPLING[0]
    spacing, _ = _calculate_proper_grid_spacing(grid)
    # a / NC instead of a / MX: stretched by MX / NC along a.
    assert spacing.x == pytest.approx(CELL[0] / grid.shape[0], rel=1e-6)
    assert spacing.x > 2.0 * CELL[0] / SAMPLING[0]


def test_normalising_restores_the_cell_sampling(cropped_map: Path) -> None:
    """Spacing comes out as the lattice edge over the sampling, per axis."""
    grid = read_ccp4_map_normalised(cropped_map).grid

    assert grid.shape == SAMPLING
    spacing, _ = _calculate_proper_grid_spacing(grid)
    assert spacing.x == pytest.approx(CELL[0] / SAMPLING[0], rel=1e-6)
    assert spacing.y == pytest.approx(CELL[1] / SAMPLING[1], rel=1e-6)
    assert spacing.z == pytest.approx(CELL[2] / SAMPLING[2], rel=1e-6)


def test_a_permuted_axis_order_is_normalised_to_xyz(permuted_map: Path) -> None:
    """An order gemmi cannot name must not be left for a reader to assume."""
    assert gemmi.read_ccp4_map(str(permuted_map)).grid.axis_order is (
        gemmi.AxisOrder.Unknown
    )

    assert read_ccp4_map_normalised(permuted_map).grid.axis_order is (
        gemmi.AxisOrder.XYZ
    )


def test_a_full_cell_xyz_map_is_left_alone(tmp_path: Path) -> None:
    """Maps from transform_f_phi_to_map are already canonical: no-op."""
    path = _written(_full_cell_map(), tmp_path, "canonical.ccp4")
    before, _ = _calculate_proper_grid_spacing(gemmi.read_ccp4_map(str(path)).grid)

    grid = read_ccp4_map_normalised(path).grid
    after, _ = _calculate_proper_grid_spacing(grid)

    assert grid.shape == SAMPLING
    assert (after.x, after.y, after.z) == pytest.approx(
        (before.x, before.y, before.z)
    )


def test_the_ccp4_loader_reads_through_the_normaliser(cropped_map: Path) -> None:
    """The density pipeline must not reach gemmi's raw grid."""
    from molib.xtal.map.helper import load_ccp4_map

    data = load_ccp4_map(
        str(cropped_map),
        expand_symmetry=False,
        carve_density=False,
        carve_density_centroid=False,
    )

    assert data is not None
    assert data.volume.shape == SAMPLING
