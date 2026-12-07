"""Extract deposition-oriented HEADER/TITLE and REMARK 290 lines from PDB sources."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Sequence

from decologr import Decologr as log

# PDB identity records commonly kept for deposition hand-off.
_PDB_HEADER_RECORD_TAGS = frozenset(
    {
        "HEADER",
        "TITLE",
        "COMPND",
        "SOURCE",
        "KEYWDS",
        "EXPDTA",
        "AUTHOR",
        "JRNL",
    }
)


def extract_remark_290_lines(remarks: Sequence[str] | None) -> List[str]:
    """
    Return REMARK 290 lines from a remark list without rewriting content.

    :param remarks: Remark strings (e.g. ``structure.raw_remarks``)
    :return: Verbatim REMARK 290 lines (newline stripped)
    """
    if not remarks:
        return []
    out: List[str] = []
    for line in remarks:
        text = str(line).rstrip("\n")
        if text.startswith("REMARK 290"):
            out.append(text)
    return out


def extract_pdb_header_record_lines(pdb_path: str | Path) -> List[str]:
    """
    Read HEADER/TITLE/… identity records from a PDB file (before ATOM/MODEL).

    :param pdb_path: Path to a PDB coordinate file
    :return: Verbatim record lines (newline stripped); empty on I/O failure
    """
    path = Path(pdb_path)
    lines: List[str] = []
    try:
        with path.open(encoding="utf-8", errors="replace") as handle:
            for raw in handle:
                tag = raw[:6].rstrip()
                if tag in ("ATOM", "HETATM", "MODEL", "ANISOU", "TER", "END"):
                    break
                if tag in _PDB_HEADER_RECORD_TAGS:
                    lines.append(raw.rstrip("\n"))
    except OSError as ex:
        log.warning(f"Could not read PDB header records from {path}: {ex}")
        return []
    return lines


def attach_source_deposition_header(
    symmetry_info: Dict[str, Any],
    structure: Any,
    pdb_path: str | Path | None = None,
) -> None:
    """
    Attach source HEADER/TITLE and REMARK 290 lines onto *symmetry_info*.

    Keys written when content is present:

    * ``source_header_lines`` — HEADER/TITLE/… from *pdb_path*
    * ``source_remark_290`` — REMARK 290 block from ``structure.raw_remarks``
      (or from *pdb_path* when the structure has none)

    :param symmetry_info: Mutable symmetry provenance dict
    :param structure: Gemmi structure (or object with ``raw_remarks``)
    :param pdb_path: Optional source PDB path for HEADER/TITLE extraction
    """
    try:
        raw_remarks = structure.raw_remarks
    except AttributeError:
        raw_remarks = None
    remarks = list(raw_remarks) if raw_remarks else []
    remark_290 = extract_remark_290_lines(remarks)
    if not remark_290 and pdb_path is not None:
        try:
            path = Path(pdb_path)
            remark_290 = [
                line.rstrip("\n")
                for line in path.read_text(
                    encoding="utf-8", errors="replace"
                ).splitlines()
                if line.startswith("REMARK 290")
            ]
        except OSError:
            remark_290 = []
    if remark_290:
        symmetry_info["source_remark_290"] = remark_290

    if pdb_path is not None:
        header_lines = extract_pdb_header_record_lines(pdb_path)
        if header_lines:
            symmetry_info["source_header_lines"] = header_lines
