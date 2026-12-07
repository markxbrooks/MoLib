"""
Integration module for symmetry mates in ElMo.

This module provides functions to integrate symmetry mates generation
with the existing ElMo molecular visualization system.
"""

from typing import Any, Dict, List, Tuple

import gemmi
from decologr import Decologr as log

from .pdb_header import (
    attach_source_deposition_header,
    extract_pdb_header_record_lines,
    extract_remark_290_lines,
)
from .symmetry import generate_symmetry_mates_from_pdb

# Re-export header helpers for callers that historically imported them here.
__all__ = [
    "attach_source_deposition_header",
    "extract_pdb_header_record_lines",
    "extract_remark_290_lines",
    "load_structure_with_symmetry_mates",
    "create_symmetry_mates_widget_info",
    "build_symmetry_mates_structure",
    "export_symmetry_mates_to_pdb",
    "export_symmetry_mates_to_mmcif",
]


def load_structure_with_symmetry_mates(
    pdb_data,
    contact_distance: float = 8.0,
    max_mates: int = 50,
    include_original: bool = True,
) -> Tuple[List[Tuple[str, gemmi.Model]], Dict[str, Any]]:
    """
    Load a structure and generate its contacting symmetry mates.

    This function is designed to be integrated with ElMo's molecular
    visualization system.

    Args:
        pdb_data: Either a path to PDB file (str) or a pandas_pdb object
        contact_distance: Distance in Å to consider molecules "contacting"
        max_mates: Maximum number of symmetry mates to generate
        include_original: Whether to include the original asymmetric unit

    Returns:
        Tuple of (named models as ``(name, gemmi.Model)`` pairs, symmetry_info)
    """
    try:
        # Determine if we have a file path or pandas_pdb object
        source_pdb_path: str | None = None
        if isinstance(pdb_data, str):
            # File path - use existing logic
            log.info(f"Loading structure with symmetry mates from file: {pdb_data}")
            source_pdb_path = pdb_data

            # Generate symmetry mates
            symmetry_mates, symmetry_info = generate_symmetry_mates_from_pdb(
                pdb_data, contact_distance, max_mates
            )

            # Load original structure
            structure = gemmi.read_structure(pdb_data)
            original_model = structure[0]

        else:
            # pandas_pdb object - need to save to temporary file or work directly
            log.info("Loading structure with symmetry mates from pandas_pdb object")

            # For now, we'll need to save the pandas_pdb to a temporary file
            # This is a limitation that could be improved in the future
            import os
            import tempfile

            with tempfile.NamedTemporaryFile(
                mode="w", suffix=".pdb", delete=False
            ) as tmp_file:
                # Write pandas_pdb to temporary file
                pdb_data.to_pdb(tmp_file.name)
                tmp_path = tmp_file.name

            try:
                # Generate symmetry mates from temporary file
                symmetry_mates, symmetry_info = generate_symmetry_mates_from_pdb(
                    tmp_path, contact_distance, max_mates
                )

                # Load original structure
                structure = gemmi.read_structure(tmp_path)
                original_model = structure[0]

            finally:
                # Clean up temporary file
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)

        attach_source_deposition_header(
            symmetry_info, structure, pdb_path=source_pdb_path
        )

        # Prepare all models for visualization
        all_models = []
        named_provenance: List[Dict[str, Any]] = []
        raw_provenance = list(symmetry_info.get("mate_provenance") or [])

        if include_original:
            # Add original asymmetric unit
            all_models.append(("original", original_model))
            named_provenance.append(
                {
                    "logical_name": "original",
                    "op_index": 0,
                    "op_string": "x,y,z",
                    "smtry_triplet": "x,y,z",
                    "smtry_matrix": [
                        [1.0, 0.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0, 0.0],
                        [0.0, 0.0, 1.0, 0.0],
                    ],
                    "is_identity": True,
                }
            )
            log.info("✅ Added original asymmetric unit")

        # Add symmetry mates
        for i, mate in enumerate(symmetry_mates):
            logical_name = f"symmetry_mate_{i+1}"
            all_models.append((logical_name, mate))
            entry: Dict[str, Any] = {
                "logical_name": logical_name,
                "op_index": None,
                "op_string": None,
                "smtry_triplet": None,
                "smtry_matrix": None,
                "is_identity": False,
            }
            if i < len(raw_provenance) and isinstance(raw_provenance[i], dict):
                entry.update(raw_provenance[i])
                entry["logical_name"] = logical_name
                entry["is_identity"] = False
            named_provenance.append(entry)

        symmetry_info["mate_provenance"] = named_provenance
        log.info(f"✅ Prepared {len(all_models)} models for visualization")

        return all_models, symmetry_info

    except Exception as e:
        log.error(f"Error loading structure with symmetry mates: {e}")
        return [], {"error": str(e)}


def create_symmetry_mates_widget_info(symmetry_info: Dict[str, Any]) -> Dict[str, Any]:
    """
    Create widget information for displaying symmetry data in the UI.

    Args:
        symmetry_info: Symmetry information dictionary

    Returns:
        Dictionary formatted for UI widgets
    """
    try:
        # Extract key information
        space_group = symmetry_info.get("space_group", "Unknown")
        unit_cell = symmetry_info.get("unit_cell", {})
        operations = symmetry_info.get("symmetry_operations", 0)

        # Create display strings
        display_info = {
            "space_group": space_group,
            "unit_cell_display": f"a={unit_cell.get('a', '--'):.2f}, "
            f"b={unit_cell.get('b', '--'):.2f}, "
            f"c={unit_cell.get('c', '--'):.2f} Å",
            "symmetry_operations": operations,
            "volume": f"{symmetry_info.get('volume', 0):.1f} Å³",
            "operations_list": [],
        }

        # Format symmetry operations for display
        for op in symmetry_info.get("operations", []):
            op_display = {
                "index": op.get("index", 0),
                "description": str(op.get("description", "Unknown")),
                "is_identity": op.get("is_identity", False),
            }
            display_info["operations_list"].append(op_display)

        return display_info

    except Exception as e:
        log.error(f"Error creating widget info: {e}")
        return {"error": str(e)}


def apply_symmetry_mates_coloring(
    models: List[Tuple[str, gemmi.Model]], color_scheme: str = "chain"
) -> List[Tuple[str, gemmi.Model, str]]:
    """
    Apply colour coding to symmetry mates for visualization.

    Args:
        models: List of (name, model) tuples
        color_scheme: Color scheme to apply ('chain', 'symmetry', 'random')

    Returns:
        List of (name, model, colour) tuples
    """
    try:
        colored_models = []

        if color_scheme == "symmetry":
            # Color by symmetry relationship
            colors = [
                "#FF6B6B",  # Red for original
                "#4ECDC4",  # Teal for mates
                "#45B7D1",  # Blue for mates
                "#96CEB4",  # Green for mates
                "#FFEAA7",  # Yellow for mates
                "#DDA0DD",  # Plum for mates
            ]

            for i, (name, model) in enumerate(models):
                if i == 0:  # Original
                    color = colors[0]
                else:  # Symmetry mates
                    color = colors[(i - 1) % (len(colors) - 1) + 1]

                colored_models.append((name, model, color))

        elif color_scheme == "chain":
            # Color by chain (default ElMo behavior)
            for name, model in models:
                colored_models.append((name, model, "default"))

        else:  # random or other schemes
            # Generate random colors for each model
            import random

            for name, model in models:
                color = f"#{random.randint(0, 0xFFFFFF):06x}"
                colored_models.append((name, model, color))

        log.info(
            f"✅ Applied {color_scheme} colour scheme to {len(colored_models)} models"
        )
        return colored_models

    except Exception as e:
        log.error(f"Error applying coloring: {e}")
        return [(name, model, "default") for name, model in models]


def _copy_model(model: gemmi.Model, model_name: str) -> gemmi.Model:
    """Deep-copy *model* into a new :class:`gemmi.Model` named *model_name*."""
    new_model = gemmi.Model(model_name)
    for chain in model:
        new_chain = gemmi.Chain(chain.name)
        for residue in chain:
            new_res = gemmi.Residue()
            new_res.name = residue.name
            new_res.seqid = residue.seqid
            new_res.subchain = residue.subchain
            new_res.flag = residue.flag
            for atom in residue:
                new_atom = gemmi.Atom()
                new_atom.name = atom.name
                new_atom.element = atom.element
                new_atom.altloc = atom.altloc
                new_atom.charge = atom.charge
                new_atom.occ = atom.occ
                new_atom.b_iso = atom.b_iso
                new_atom.aniso = atom.aniso
                new_atom.pos = atom.pos
                new_res.add_atom(new_atom)
            new_chain.add_residue(new_res)
        new_model.add_chain(new_chain)
    return new_model


def _format_smtry_remarks(serial: int, matrix: list) -> List[str]:
    """Format fractional 3×4 Seitz rows as PDB REMARK 290 SMTRY lines."""
    lines: List[str] = []
    for row_index, row in enumerate(matrix[:3], start=1):
        r0, r1, r2, t = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        lines.append(
            f"REMARK 290   SMTRY{row_index}  {serial:3d}"
            f"{r0:10.6f}{r1:10.6f}{r2:10.6f}{t:15.5f}"
        )
    return lines


def _apply_symmetry_info(
    structure: gemmi.Structure,
    models: List[Tuple[str, gemmi.Model]],
    symmetry_info: Dict[str, Any] | None,
) -> None:
    """Attach unit cell, space group, REMARK 99 labels, and SMTRY provenance."""
    if not symmetry_info:
        structure.raw_remarks = [
            "REMARK  99 ELMO SYMMETRY MATES EXPORT",
            *[
                f"REMARK  99 MODEL {i} {name}"
                for i, (name, _) in enumerate(models, start=1)
            ],
        ]
        return

    unit_cell = symmetry_info.get("unit_cell") or {}
    try:
        structure.cell = gemmi.UnitCell(
            float(unit_cell["a"]),
            float(unit_cell["b"]),
            float(unit_cell["c"]),
            float(unit_cell["alpha"]),
            float(unit_cell["beta"]),
            float(unit_cell["gamma"]),
        )
    except (KeyError, TypeError, ValueError):
        pass

    space_group = symmetry_info.get("space_group")
    if space_group:
        structure.spacegroup_hm = str(space_group)

    remarks: List[str] = []
    source_header = list(symmetry_info.get("source_header_lines") or [])
    source_remark_290 = list(symmetry_info.get("source_remark_290") or [])
    if source_header:
        remarks.extend(str(line) for line in source_header)
    if source_remark_290:
        remarks.append("REMARK  99 SOURCE REMARK 290 (VERBATIM)")
        remarks.extend(str(line) for line in source_remark_290)

    remarks.append("REMARK  99 ELMO SYMMETRY MATES EXPORT")
    if space_group:
        remarks.append(f"REMARK  99 SPACE GROUP {space_group}")

    provenance = list(symmetry_info.get("mate_provenance") or [])
    by_name = {
        str(entry.get("logical_name")): entry
        for entry in provenance
        if isinstance(entry, dict) and entry.get("logical_name")
    }

    remarks.append("REMARK 290 CRYSTALLOGRAPHIC SYMMETRY (FRACTIONAL SMTRY)")
    for i, (name, _) in enumerate(models, start=1):
        entry = by_name.get(name)
        if entry is None and i - 1 < len(provenance) and isinstance(
            provenance[i - 1], dict
        ):
            entry = provenance[i - 1]
        if entry:
            op_index = entry.get("op_index")
            triplet = entry.get("smtry_triplet") or entry.get("op_string") or ""
            remarks.append(
                f"REMARK  99 MODEL {i} {name} OP_INDEX {op_index} OP {triplet}"
            )
            matrix = entry.get("smtry_matrix")
            if matrix:
                remarks.extend(_format_smtry_remarks(i, matrix))
        else:
            remarks.append(f"REMARK  99 MODEL {i} {name}")

    structure.raw_remarks = remarks


def build_symmetry_mates_structure(
    models: List[Tuple[str, gemmi.Model]],
    symmetry_info: Dict[str, Any] | None = None,
) -> gemmi.Structure:
    """
    Merge named models into one multi-model :class:`gemmi.Structure`.

    When *symmetry_info* provides ``unit_cell`` / ``space_group``, those are
    written onto the structure. REMARK 99 lines record logical model names
    (``original``, ``symmetry_mate_N``, …). When ``source_header_lines`` /
    ``source_remark_290`` are present, those are emitted first as a verbatim
    source deposition header block.

    :param models: ``(logical_name, gemmi.Model)`` pairs
    :param symmetry_info: Optional dict from symmetry generation
    :return: Structure ready for PDB or mmCIF write
    """
    structure = gemmi.Structure()
    structure.name = "symmetry_mates"
    for i, (name, model) in enumerate(models, start=1):
        structure.add_model(_copy_model(model, str(i)))
    _apply_symmetry_info(structure, models, symmetry_info)
    return structure


def export_symmetry_mates_to_pdb(
    models: List[Tuple[str, gemmi.Model]],
    output_path: str,
    symmetry_info: Dict[str, Any] | None = None,
) -> bool:
    """
    Export all models (original + symmetry mates) to a single PDB file.

    :param models: List of (name, model) tuples
    :param output_path: Output PDB file path
    :param symmetry_info: Optional unit cell / space group / provenance
    :return: True if successful, False otherwise
    """
    try:
        log.info(f"💾 Exporting {len(models)} models to: {output_path}")
        structure = build_symmetry_mates_structure(models, symmetry_info)
        structure.write_pdb(output_path)
        log.info(f"✅ Successfully exported to: {output_path}")
        return True
    except Exception as e:
        log.error(f"Error exporting symmetry mates: {e}")
        return False


def export_symmetry_mates_to_mmcif(
    models: List[Tuple[str, gemmi.Model]],
    output_path: str,
    symmetry_info: Dict[str, Any] | None = None,
) -> bool:
    """
    Export all models (original + symmetry mates) to an mmCIF file.

    :param models: List of (name, model) tuples
    :param output_path: Output ``.cif`` / ``.mmcif`` path
    :param symmetry_info: Optional unit cell / space group / provenance
    :return: True if successful, False otherwise
    """
    try:
        log.info(f"💾 Exporting {len(models)} models to mmCIF: {output_path}")
        structure = build_symmetry_mates_structure(models, symmetry_info)
        document = structure.make_mmcif_document()
        document.write_file(output_path)
        log.info(f"✅ Successfully exported mmCIF to: {output_path}")
        return True
    except Exception as e:
        log.error(f"Error exporting symmetry mates to mmCIF: {e}")
        return False


def get_symmetry_mates_statistics(
    models: List[Tuple[str, gemmi.Model]],
) -> Dict[str, Any]:
    """
    Get statistics about the loaded models and symmetry mates.

    Args:
        models: List of (name, model) tuples

    Returns:
        Dictionary with statistics
    """
    try:
        stats = {
            "total_models": len(models),
            "original_model": None,
            "symmetry_mates": 0,
            "total_atoms": 0,
            "total_residues": 0,
            "total_chains": 0,
            "model_details": [],
        }

        for name, model in models:
            # Count atoms, residues, chains
            atom_count = sum(len(residue) for chain in model for residue in chain)
            residue_count = sum(len(chain) for chain in model)
            chain_count = len(model)

            # Update totals
            stats["total_atoms"] += atom_count
            stats["total_residues"] += residue_count
            stats["total_chains"] += chain_count

            # Model details
            model_detail = {
                "name": name,
                "atoms": atom_count,
                "residues": residue_count,
                "chains": chain_count,
            }
            stats["model_details"].append(model_detail)

            # Identify original vs symmetry mates
            if name == "original":
                stats["original_model"] = model_detail
            else:
                stats["symmetry_mates"] += 1

        log.info(
            f"📊 Statistics: {stats['total_models']} models, "
            f"{stats['total_atoms']} atoms, {stats['symmetry_mates']} symmetry mates"
        )

        return stats

    except Exception as e:
        log.error(f"Error calculating statistics: {e}")
        return {"error": str(e)}
