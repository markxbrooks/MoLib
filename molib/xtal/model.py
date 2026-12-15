"""
Integration module for symmetry mates in ElMo.

This module provides functions to integrate symmetry mates generation
with the existing ElMo molecular visualization system.
"""
import gemmi
from gemmi import Atom, Position

from collections.abc import Callable

from molib.xtal.position import copy_atom_to_pos


def _copy_model(
    model: gemmi.Model,
    model_number: int,
    position_for_atom: Callable[[gemmi.Atom], gemmi.Position],
) -> gemmi.Model:
    """Copy a model, using *position_for_atom* to position each copied atom.

    :param model: Model to copy
    :param model_number: Number of the new model (gemmi models are numbered,
        not named: ``gemmi.Model`` refuses a name such as a chain id)
    :param position_for_atom: Where to put the copy of each atom
    :return: The copy
    """
    copied_model = gemmi.Model(model_number)

    for chain in model:
        copied_chain = gemmi.Chain(chain.name)

        for residue in chain:
            copied_residue = gemmi.Residue()
            copied_residue.name = residue.name
            copied_residue.seqid = residue.seqid
            copied_residue.subchain = residue.subchain
            copied_residue.flag = residue.flag

            for atom in residue:
                copied_atom = copy_atom_to_pos(atom, position_for_atom(atom))
                copied_residue.add_atom(copied_atom)

            copied_chain.add_residue(copied_residue)

        copied_model.add_chain(copied_chain)

    return copied_model


def atom_pos(atom: Atom) -> Position:
    pos = atom.pos
    return pos