from dataclasses import dataclass

# User multiplier on absolute SS widths (Helix 2.25 / Sheet 2.50 / Coil 0.60 Å).
RIBBON_WIDTH_SCALE = 1.0


@dataclass
class RibbonStyleConfig:
    """Ribbon cross-section style and B-spline width scale (context-based API)."""

    style: str
    width_scale: float = RIBBON_WIDTH_SCALE
    use_ribbons_style: bool = True
    #: Append a Ribbons-style arrowhead at the C-terminus when geometry exposes ribbon edges.
    has_arrow: bool = False
    #: Shift B-spline samples so the ribbon centre tracks Cα (``ForceGuideLinesPro``).
    force_thru_ca: bool = True
