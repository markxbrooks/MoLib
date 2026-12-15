"""Symmetry mates are whole, numbered copies of the model.

Regression test: gemmi models are numbered, not named, and ``gemmi.Model``
refuses a chain id such as ``"A"``. Building a mate used to pass the chain
id, so every symmetry mate failed with "incompatible function arguments".
"""

from __future__ import annotations

import gemmi
import pytest

from molib.xtal.model import _copy_model, atom_pos
from molib.xtal.symmetry import SymmetryMatesGenerator
from molib.xtal.symmetry_integration import build_symmetry_mates_structure


def _two_chain_model() -> gemmi.Model:
    model = gemmi.Model(1)
    for chain_id, x in (("A", 1.0), ("B", 6.0)):
        chain = gemmi.Chain(chain_id)
        residue = gemmi.Residue()
        residue.name = "GLY"
        residue.seqid = gemmi.SeqId(1, " ")
        for name, dx in (("N", 0.0), ("CA", 1.4)):
            atom = gemmi.Atom()
            atom.name = name
            atom.element = gemmi.Element("C" if name == "CA" else "N")
            atom.pos = gemmi.Position(x + dx, 2.0, 3.0)
            residue.add_atom(atom)
        chain.add_residue(residue)
        model.add_chain(chain)
    return model


def _positions(model: gemmi.Model) -> list[tuple[str, str, gemmi.Position]]:
    return [
        (chain.name, atom.name, atom.pos)
        for chain in model
        for residue in chain
        for atom in residue
    ]


def test_copy_model_numbers_the_copy_and_keeps_every_chain() -> None:
    copied = _copy_model(_two_chain_model(), 7, atom_pos)
    assert copied.num == 7
    assert [chain.name for chain in copied] == ["A", "B"]
    assert [(c, a) for c, a, _ in _positions(copied)] == [
        ("A", "N"),
        ("A", "CA"),
        ("B", "N"),
        ("B", "CA"),
    ]


def test_a_symmetry_mate_is_the_whole_model_moved_by_the_operation() -> None:
    model = _two_chain_model()
    cell = gemmi.UnitCell(20.0, 30.0, 40.0, 90.0, 90.0, 90.0)
    op = gemmi.Op("-x,y+1/2,-z")  # P 21 screw axis

    mate = SymmetryMatesGenerator()._apply_symmetry_operation(model, cell, op, 3)

    assert mate.num == 3
    assert [chain.name for chain in mate] == ["A", "B"]
    for (_, _, original), (_, _, moved) in zip(_positions(model), _positions(mate)):
        frac = op.apply_to_xyz(list(cell.fractionalize(original).tolist()))
        expected = cell.orthogonalize(gemmi.Fractional(*[f % 1.0 for f in frac]))
        assert moved.dist(expected) == pytest.approx(0.0, abs=1e-6)


def test_mates_combine_into_one_numbered_structure() -> None:
    model = _two_chain_model()
    structure = build_symmetry_mates_structure(
        [("original", model), ("mate 1", _copy_model(model, 2, atom_pos))]
    )
    assert [m.num for m in structure] == [1, 2]
