from __future__ import annotations

from picogl.utils.strenum import StrEnum


class SecondaryStructureType(StrEnum):
    """Secondary structure types with string mappings for backward compatibility."""

    ALPHA_HELIX = "H"  # Alpha helix
    ALPHA_HELIX2 = "A"  # Alpha helix
    BETA_STRAND = "E"  # Beta strand/sheet
    TURN = "T"  # Turn
    BEND = "S"  # Bend
    HELIX_3_10 = "G"  # 3-10 helix
    HELIX_3_10_2 = "3"  # 3-10 helix
    HELIX_3_10_3 = "L"  # 3-10 helix
    PI_HELIX = "I"  # Pi helix
    BETA_BRIDGE = "B"  # Beta bridge
    COIL = " "  # Coil/loop (space character for compatibility)
    COIL2 = "C"  # Coil/loop (space character for compatibility)

    @classmethod
    def from_string(cls, value: str) -> "SecondaryStructureType":
        """Convert string value to enum, with fallback to COIL."""
        # Handle common string representations
        string_map = {
            "H": cls.ALPHA_HELIX,
            "h": cls.ALPHA_HELIX,
            "E": cls.BETA_STRAND,
            "T": cls.TURN,
            "S": cls.BEND,
            "A": cls.ALPHA_HELIX2,  # classic Ribbons sheet/arrow code
            "G": cls.HELIX_3_10,
            "3": cls.HELIX_3_10_2,
            "L": cls.HELIX_3_10_3,
            "I": cls.PI_HELIX,
            "B": cls.BETA_BRIDGE,
            " ": cls.COIL,
            "-": cls.COIL,
            "C": cls.COIL2,
            "c": cls.COIL2,
        }
        return string_map.get(value, cls.COIL)

    def to_string(self) -> str:
        """Convert enum to string representation."""
        return self.value


HELIX_TYPES = {
    SecondaryStructureType.ALPHA_HELIX,
    SecondaryStructureType.HELIX_3_10,
    SecondaryStructureType.HELIX_3_10_2,
    SecondaryStructureType.HELIX_3_10_3,
    SecondaryStructureType.PI_HELIX,
}

SHEET_TYPES = {
    SecondaryStructureType.BETA_STRAND,
    SecondaryStructureType.BETA_BRIDGE,
}

COIL_TYPES = {
    SecondaryStructureType.COIL,
    SecondaryStructureType.COIL2,
    SecondaryStructureType.TURN,
    SecondaryStructureType.BEND,
}


def normalize_ss(ss: str | SecondaryStructureType) -> SecondaryStructureType:
    if isinstance(ss, SecondaryStructureType):
        return ss
    return SecondaryStructureType.from_string(ss)


class SecondaryStructureWidth:
    """Ribbon guide full edge-to-edge width defaults (Å), matching classic Ribbons.

    From ``defaults.cpp``: ``HelixWidth=2.25``, ``SheetWidth=2.50``,
    ``CoilWidth=0.60``. Guide edges are offset by ``±0.5 * width``.
    """

    HELIX = 2.25
    SHEET = 2.50
    COIL = 0.60


# Classic Ribbons ``get_width`` also treats ``S``/``A`` as sheet.
_RIBBONS_SHEET_CODES = SHEET_TYPES | {
    SecondaryStructureType.BEND,  # "S"
    SecondaryStructureType.ALPHA_HELIX2,  # "A" (sheet/arrow in Ribbons)
}


def _width_for(ss: SecondaryStructureType) -> float:
    if ss in HELIX_TYPES:
        return SecondaryStructureWidth.HELIX
    if ss in _RIBBONS_SHEET_CODES:
        return SecondaryStructureWidth.SHEET
    return SecondaryStructureWidth.COIL
