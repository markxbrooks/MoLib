"""Unit tests for Ribbons-style guide flip continuity and edge frames."""

from __future__ import annotations

import numpy as np
import pytest

from molib.calc.geometry.ribbons_bspline import (
    RibbonBuilderGeometryContext,
    RibbonStyle,
    build_ellipse_ribbon,
    build_square_ribbon,
    calculate_frenet_frame_from_edges,
    calculate_guide_points,
    evaluate_bspline_chain,
    force_guide_lines_through_ca,
    generate_ribbon_geometry_ribbons_style,
)


def _synthetic_peptide_chain(n: int = 12) -> tuple[np.ndarray, np.ndarray]:
    """Build CA/O coords whose peptide planes alternate without flip_check."""
    ca = np.zeros((n, 3), dtype=np.float32)
    o = np.zeros((n, 3), dtype=np.float32)
    for i in range(n):
        ca[i] = (float(i) * 3.8, 0.8 * np.sin(i * 0.35), 0.0)
        # Alternating peptide-plane normals relative to chain direction.
        side = 1.0 if (i % 2 == 0) else -1.0
        o[i] = ca[i] + np.array([0.0, 0.0, side * 2.4], dtype=np.float32)
    return ca, o


def _edge_directions(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    d = q - p
    norms = np.linalg.norm(d, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    return d / norms


def test_guide_flip_check_keeps_edge_continuity() -> None:
    """Consecutive p−q directions should not jump ~180° after flip_check."""
    ca, o = _synthetic_peptide_chain(14)
    p, q = calculate_guide_points(ca, o_coords=o, width=1.0)
    # Interior guides are filled for residues 1..n-2 at indices 2..n-1
    dirs = _edge_directions(p[2 : len(ca)], q[2 : len(ca)])
    dots = np.sum(dirs[:-1] * dirs[1:], axis=1)
    assert np.all(dots > 0.0), f"edge flip detected: min dot={dots.min():.3f}"


def test_guide_flip_check_would_fail_without_toggle() -> None:
    """Sanity: alternating O without continuity produces opposing peptide d."""
    ca, o = _synthetic_peptide_chain(10)
    # Replicate MakeProBSguides peptide d without flip.
    ds = []
    for k in range(1, len(ca) - 1):
        a = ca[k + 1] - ca[k]
        b = o[k] - ca[k]
        c = np.cross(a, b)
        c /= np.linalg.norm(c) + 1e-12
        d = np.cross(c, a)
        d /= np.linalg.norm(d) + 1e-12
        ds.append(d)
    ds = np.asarray(ds)
    raw_dots = np.sum(ds[:-1] * ds[1:], axis=1)
    assert np.any(raw_dots < 0.0), "fixture must include opposing peptide planes"


def test_force_thru_ca_reduces_ca_distance() -> None:
    ca, o = _synthetic_peptide_chain(16)
    p, q = calculate_guide_points(ca, o_coords=o, width=1.0)
    samples = 4
    center = evaluate_bspline_chain(0.5 * (p + q), samples)
    p_s = evaluate_bspline_chain(p, samples)
    q_s = evaluate_bspline_chain(q, samples)

    def mean_ca_dist(cline: np.ndarray) -> float:
        dists = [
            float(np.min(np.linalg.norm(cline - ca[i], axis=1)))
            for i in range(2, len(ca) - 2)
        ]
        return float(np.mean(dists))

    before = mean_ca_dist(center)
    center2, _, _ = force_guide_lines_through_ca(
        ca, center, p_s, q_s, samples_per_segment=samples
    )
    after = mean_ca_dist(center2)
    assert after < before


def test_force_thru_ca_flag_changes_geometry() -> None:
    ca, o = _synthetic_peptide_chain(16)
    geom_on, _, _ = generate_ribbon_geometry_ribbons_style(
        ca,
        o_coords=o,
        width=1.0,
        samples_per_segment=4,
        style=RibbonStyle.SQUARE,
        force_thru_ca=True,
    )
    geom_off, _, _ = generate_ribbon_geometry_ribbons_style(
        ca,
        o_coords=o,
        width=1.0,
        samples_per_segment=4,
        style=RibbonStyle.SQUARE,
        force_thru_ca=False,
    )
    v_on = np.asarray(geom_on.vertices if hasattr(geom_on, "vertices") else geom_on[0])
    v_off = np.asarray(
        geom_off.vertices if hasattr(geom_off, "vertices") else geom_off[0]
    )
    assert not np.allclose(v_on, v_off, atol=1e-5)


def test_square_ribbon_uses_edge_based_frames() -> None:
    """Square extrusion orientation must match edge-derived binormals."""
    ca, o = _synthetic_peptide_chain(14)
    p, q = calculate_guide_points(ca, o_coords=o, width=1.0)
    samples = 4
    center = evaluate_bspline_chain(0.5 * (p + q), samples)
    p_s = evaluate_bspline_chain(p, samples)
    q_s = evaluate_bspline_chain(q, samples)
    tangents, normals, binormals, widths = calculate_frenet_frame_from_edges(
        p_s, center, q_s
    )
    ctx = RibbonBuilderGeometryContext(
        centerline=center,
        p_spline=p_s,
        q_spline=q_s,
        normals=normals,
        binormals=binormals,
        tangents=tangents,
        width=1.0,
        widths=widths,
        num_threads=8,
    )
    square = build_square_ribbon(ctx)
    ellipse = build_ellipse_ribbon(ctx)

    # Both builders consume the same TNB; vertex clouds should share the
    # same centreline and span along the edge (binormal) axis.
    sq = square.vertices.reshape(len(center), -1, 3)
    el = ellipse.vertices.reshape(len(center), -1, 3)
    sq_centres = sq.mean(axis=1)
    el_centres = el.mean(axis=1)
    assert np.allclose(sq_centres, center, atol=1e-4)
    assert np.allclose(el_centres, center, atol=1e-4)

    # Square corner offsets projected onto binormal should be non-trivial and
    # aligned with the edge frame (not an independent parallel-transport frame).
    offset = sq - center[:, None, :]
    proj = np.sum(offset * binormals[:, None, :], axis=2)
    assert float(np.max(np.abs(proj))) > 0.1
