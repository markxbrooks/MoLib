"""SS-dependent ribbon guide widths match classic Ribbons defaults."""

from __future__ import annotations

import numpy as np

from molib.calc.geometry.ribbons_bspline import calculate_guide_points, get_width
from molib.entities.secondary_structure_type import SecondaryStructureWidth


def test_get_width_classic_defaults() -> None:
    assert get_width("H", "H") == SecondaryStructureWidth.HELIX
    assert get_width("E", "E") == SecondaryStructureWidth.SHEET
    assert get_width(" ", " ") == SecondaryStructureWidth.COIL
    assert get_width("H", "E") == 0.5 * (
        SecondaryStructureWidth.HELIX + SecondaryStructureWidth.SHEET
    )


def test_helix_guides_narrower_than_sheet() -> None:
    n = 10
    ca = np.zeros((n, 3), dtype=np.float32)
    ca[:, 0] = np.arange(n) * 3.8
    o = ca + np.array([0.0, 0.0, 2.4], dtype=np.float32)
    ss_h = np.asarray(["H"] * n, dtype=object)
    ss_e = np.asarray(["E"] * n, dtype=object)

    ph, qh = calculate_guide_points(ca, o_coords=o, ss_types=ss_h, width=1.0)
    pe, qe = calculate_guide_points(ca, o_coords=o, ss_types=ss_e, width=1.0)

    # Interior guide at residue 2 (guide index 3)
    wh = float(np.linalg.norm(qh[3] - ph[3]))
    we = float(np.linalg.norm(qe[3] - pe[3]))
    assert we > wh
    assert abs(wh - SecondaryStructureWidth.HELIX) < 0.15
    assert abs(we - SecondaryStructureWidth.SHEET) < 0.15


def test_no_helix_width_inflate() -> None:
    """Regression: helix must not get an extra ×5.2 inflate."""
    assert get_width("H", "H") < 3.0
