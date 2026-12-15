"""
Integration module for symmetry mates in ElMo.

This module provides functions to integrate symmetry mates generation
with the existing ElMo molecular visualization system.
"""
import gemmi
from gemmi import Atom, Position


def copy_atom_to_pos(atom: Atom, pos: Position) -> Atom:
    new_atom = gemmi.Atom()
    new_atom.name = atom.name
    new_atom.element = atom.element
    new_atom.altloc = atom.altloc
    new_atom.charge = atom.charge
    new_atom.occ = atom.occ
    new_atom.b_iso = atom.b_iso
    new_atom.aniso = atom.aniso
    new_atom.pos = pos
    return new_atom