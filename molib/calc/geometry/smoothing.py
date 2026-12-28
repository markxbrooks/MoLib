import numpy as np
from collections.abc import Sequence
from dataclasses import dataclass

from numpy.typing import NDArray

from molib.calc.geometry.angle import (
    dihedral_angle,
    rotate_vector_around_axis,
    smooth_torsion_angles,
)
from scipy import ndimage
from scipy.signal import savgol_filter

from molib.core.constants import MoLibConstant
from molib.core.vectorlike import Vector3Like
from picogl.core.coordinate import Coordinate3D


@dataclass(slots=True)
class ArrowFace:
    """Geometric representation of an arrow face."""

    center: NDArray[np.float64]  # Shape (3,)
    normal: NDArray[np.float64]  # Shape (3,)

    @classmethod
    def from_coords(
        cls,
        center: Coordinate3D,
        normal: Coordinate3D,
    ) -> "ArrowFace":
        """Build a face from anything vector-like, taking a copy of each.

        The copy matters: :func:`_as_vec3_f64` reshapes rather than copies an
        array that is already ``float64`` of shape ``(3,)``, and a reshape is
        a view. Without this the face would share memory with whatever the
        caller still holds, and change under it - which an identity check
        would not reveal, the view being a separate object over one buffer.

        :param center: Centre of the face, as a point or a vector of three
        :param normal: Normal of the face, as a point or a vector of three
        :return: A face owning its own arrays
        """
        return cls(
            center=_as_vec3_f64(center).copy(),
            normal=_as_vec3_f64(normal).copy(),
        )

    def with_normal(self, normal: np.ndarray) -> "ArrowFace":
        """Copy this face, carrying a different normal.

        What a smoothing step returns: the turned normal on the face it came
        from, leaving the original to be compared against.

        :param normal: Replacement normal, as a point or a vector of three
        :return: A new face with this one's centre and the given normal
        """
        return ArrowFace(
            center=self.center.copy(),
            normal=_as_vec3_f64(normal).copy(),
        )


def _as_vec3_f64(
    v: np.ndarray | Vector3Like | Sequence[float],
) -> NDArray[np.float64]:
    """Coerce an array, a sequence, or an x/y/z point to shape ``(3,)`` float64.

    The middle branch tests :class:`~molib.core.vectorlike.Vector3Like`, not one
    concrete class: the callers between them pass ``Point3D``, ``Vector3``,
    ``Coordinate3D`` and ElMo's ``Vec3View``, which share no base but all carry
    the three components. Naming one of them here would send the other three to
    the array branch, where ``float()`` has nothing to work with and raises.

    :param v: An array of three, a sequence of three, or a point with
        ``x``/``y``/``z``
    :return: A fresh or reshaped array of shape ``(3,)`` and dtype float64
    """
    if isinstance(v, np.ndarray):
        return np.asarray(v, dtype=np.float64).reshape(
            3,
        )
    if isinstance(v, Vector3Like):
        return np.array([float(v.x), float(v.y), float(v.z)], dtype=np.float64)
    return np.asarray(v, dtype=np.float64).reshape(
        3,
    )


def apply_torsion_smoothing(backbone_points: np.ndarray, normal_vectors: np.ndarray, window: int = 5):
    """
    Given backbone points and normal vectors, smooth the torsion (dihedral) angles,
    then rotate each normal so its plane follows the smoothed torsion.
    Returns new normals array.

    Args:
        backbone_points: Array of backbone point coordinates
        normal_vectors: Array of normal vectors
        window: Window size for torsion angle smoothing (default 5)
    """
    n = len(backbone_points)
    # Calculate torsion angles for each 4-point segment
    torsion_angles = []
    for i in range(n - 3):
        a = dihedral_angle(
            backbone_points[i],
            backbone_points[i + 1],
            backbone_points[i + 2],
            backbone_points[i + 3],
        )
        torsion_angles.append(a)
    torsion_angles = np.array(torsion_angles)

    # Filter out NaN values and replace with 0
    torsion_angles = np.nan_to_num(torsion_angles, nan=0.0)

    # Smooth torsion angles with configurable window size
    smoothed_angles = smooth_torsion_angles(torsion_angles, window=window)

    # Filter out NaN values from smoothed angles as well
    smoothed_angles = np.nan_to_num(smoothed_angles, nan=0.0)

    # Apply torsion smoothing to normals
    new_normals = np.copy(normal_vectors)
    for i in range(1, n - 2):
        axis = backbone_points[i + 1] - backbone_points[i]
        axis_norm = np.linalg.norm(axis)
        if axis_norm < MoLibConstant.EPSILON_8:
            continue
        axis = axis / axis_norm
        # Rotate the normal at i+1 by the difference between smoothed and raw torsion
        raw_angle = torsion_angles[i - 1] if i - 1 < len(torsion_angles) else 0
        smooth_angle = smoothed_angles[i - 1] if i - 1 < len(smoothed_angles) else 0
        delta_angle = smooth_angle - raw_angle
        # Rotate the normal
        new_normals[i + 1] = rotate_vector_around_axis(
            normal_vectors[i + 1], axis, delta_angle
        )
    return new_normals


#: Most one call to :func:`apply_arrow_dihedral_smoothing` will turn a normal,
#: in radians. A join sharper than this is eased over several segments.
MAX_ARROW_SMOOTHING_STEP = np.radians(10.0)

#: Below this separation, in radians, two normals count as aligned and are
#: left alone. It has to clear the noise floor of ``arccos`` near 1, where a
#: dot product one rounding error short of unity reports about 2e-8 radians
#: rather than zero; a tighter bound would let a settled normal keep drifting.
#: At 1e-6 radians this is 6e-5 degrees, far under a pixel of shading.
ALIGNED_TOLERANCE = MoLibConstant.EPSILON_6


def apply_arrow_dihedral_smoothing(
    arrow_face: ArrowFace,
    previous_face: ArrowFace,
    smoothing_factor: float = 0.7,
) -> np.ndarray:
    """Turn an arrow face normal towards the previous face's, easing the join.

    The result never sits further from *previous_face*'s normal than the input
    did: the angle between two normals is unsigned, and the rotation axis
    carries the direction. Reading a sign off the vector between the face
    centres, as this once did, turned the normal away from its neighbour
    whenever the strand happened to run the other way - widening the join it
    exists to close.

    One call turns by at most :data:`MAX_ARROW_SMOOTHING_STEP`, so a sharp
    join is eased over consecutive segments rather than snapped straight.

    Both faces are taken as given: :meth:`ArrowFace.from_coords` is where
    anything vector-like becomes one float64 vector of three, and the normals
    are assumed unit length.

    :param arrow_face: The arrow face, whose normal is turned
    :param previous_face: The face before it, which the normal turns towards
    :param smoothing_factor: How far to turn, 0.0 for none and 1.0 to align
        as far as the per-call cap allows
    :return: The turned normal, shape ``(3,)``
    """
    arrow_face_normal = arrow_face.normal
    prev_face_normal = previous_face.normal

    # Coincident face centres mean degenerate geometry, with no transition
    # to smooth.
    if np.linalg.norm(arrow_face.center - previous_face.center) < MoLibConstant.EPSILON_8:
        return arrow_face_normal

    # The angle between two normals is unsigned, and the direction to turn is
    # carried by the rotation axis below: rotating the arrow normal about
    # ``cross(arrow, prev)`` by a positive angle turns it towards the previous
    # normal, along the shorter arc.
    cos_angle = np.dot(prev_face_normal, arrow_face_normal)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    dihedral_angle = np.arccos(cos_angle)

    # Already aligned: there is nothing to turn, and the cross product below
    # would vanish and hand the rotation an arbitrary axis. Turning by a
    # rounding error about an arbitrary axis is how a settled normal drifts.
    if dihedral_angle < ALIGNED_TOLERANCE:
        return arrow_face_normal

    # Apply smoothing to the dihedral angle
    # When smoothing_factor = 0.0: no change (smoothed_angle = 0)
    # When smoothing_factor = 1.0: full alignment (smoothed_angle = dihedral_angle)
    smoothed_angle = dihedral_angle * smoothing_factor

    # Cap one step at 10 degrees, so a sharp join is eased over several
    # segments rather than snapped straight in one.
    smoothed_angle = min(smoothed_angle, MAX_ARROW_SMOOTHING_STEP)

    # Calculate the rotation axis as the cross product of the two normals
    # This gives us the axis perpendicular to both normals
    rotation_axis = np.cross(arrow_face_normal, prev_face_normal)
    rotation_axis_norm = np.linalg.norm(rotation_axis)

    if rotation_axis_norm < MoLibConstant.EPSILON_8:
        # If normals are parallel, use a perpendicular vector
        # Find any vector perpendicular to the arrow normal
        if abs(arrow_face_normal[0]) < 0.9:
            rotation_axis = np.cross(arrow_face_normal, np.array([1.0, 0.0, 0.0]))
        else:
            rotation_axis = np.cross(arrow_face_normal, np.array([0.0, 1.0, 0.0]))
        rotation_axis_norm = np.linalg.norm(rotation_axis)

        if rotation_axis_norm < MoLibConstant.EPSILON_8:
            return arrow_face_normal

    rotation_axis = rotation_axis / rotation_axis_norm

    # Apply the smoothed rotation to the arrow normal
    # We want to rotate from the current arrow normal towards the previous normal
    # The rotation angle should be the smoothed angle
    smoothed_arrow_normal = rotate_vector_around_axis(
        arrow_face_normal, rotation_axis, smoothed_angle
    )

    return smoothed_arrow_normal


def apply_gaussian_smoothing(vectors: np.ndarray, sigma=2.0):
    """
    Apply Gaussian smoothing to a set of vectors for ultra-smooth transitions.

    Args:
        vectors: Array of vectors to smooth (N, 3)
        sigma: Standard deviation for Gaussian kernel (default: 2.0)

    Returns:
        Smoothed vectors array (N, 3)
    """
    if len(vectors) < 3:
        return vectors.copy()

    # Apply Gaussian smoothing to each component
    smoothed_vectors = np.zeros_like(vectors)
    for i in range(3):  # x, y, z components
        smoothed_vectors[:, i] = ndimage.gaussian_filter1d(vectors[:, i], sigma=sigma)

    # Normalize the smoothed vectors
    norms = np.linalg.norm(smoothed_vectors, axis=1, keepdims=True)
    norms[norms < MoLibConstant.EPSILON_8] = 1.0  # Avoid division by zero
    smoothed_vectors = smoothed_vectors / norms

    return smoothed_vectors


def apply_gaussian_smoothing_positions(points: np.ndarray, sigma=1.0):
    """
    Apply Gaussian smoothing along the sequence to position arrays (N, 3).
    Unlike vector smoothing, this does NOT normalize outputs.

    Args:
        points: np.ndarray of shape (N, 3)
        sigma: Standard deviation for the Gaussian kernel

    Returns:
        np.ndarray of shape (N, 3) with smoothed positions
    """
    if len(points) < 3:
        return points.copy()

    smoothed = np.zeros_like(points)
    for i in range(3):
        smoothed[:, i] = ndimage.gaussian_filter1d(points[:, i], sigma=sigma)
    return smoothed


def apply_savitzky_golay_smoothing(vectors: np.ndarray, window_length: int = 15, polyorder: int = 3):
    """
    Apply Savitzky-Golay smoothing to vectors for preserving features while smoothing.

    Args:
        vectors: Array of vectors to smooth (N, 3)
        window_length: Window length for Savitzky-Golay filter (must be odd)
        polyorder: Polynomial order (must be less than window_length)

    Returns:
        Smoothed vectors array (N, 3)
    """
    if len(vectors) < window_length:
        return vectors.copy()

    # Ensure window_length is odd
    if window_length % 2 == 0:
        window_length += 1

    # Ensure polyorder is valid
    polyorder = min(polyorder, window_length - 1)

    smoothed_vectors = np.zeros_like(vectors)
    for i in range(3):  # x, y, z components
        smoothed_vectors[:, i] = savgol_filter(vectors[:, i], window_length, polyorder)

    # Normalize the smoothed vectors
    norms = np.linalg.norm(smoothed_vectors, axis=1, keepdims=True)
    norms[norms < MoLibConstant.EPSILON_8] = 1.0  # Avoid division by zero
    smoothed_vectors = smoothed_vectors / norms

    return smoothed_vectors


def apply_adaptive_smoothing(vectors: np.ndarray, curvature_threshold: float = 0.1):
    """
    Apply adaptive smoothing based on local curvature - more smoothing in high-curvature regions.

    Args:
        vectors: Array of vectors to smooth (N, 3)
        curvature_threshold: Threshold for high curvature detection

    Returns:
        Smoothed vectors array (N, 3)
    """
    if len(vectors) < 5:
        return vectors.copy()

    # Calculate local curvature
    curvatures = []
    for i in range(1, len(vectors) - 1):
        # Calculate curvature as the angle between consecutive segments
        v1 = vectors[i] - vectors[i - 1]
        v2 = vectors[i + 1] - vectors[i]

        v1_norm = np.linalg.norm(v1)
        v2_norm = np.linalg.norm(v2)

        if v1_norm > MoLibConstant.EPSILON_8 and v2_norm > MoLibConstant.EPSILON_8:
            cos_angle = np.dot(v1, v2) / (v1_norm * v2_norm)
            cos_angle = np.clip(cos_angle, -1.0, 1.0)
            curvature = 1.0 - cos_angle  # Higher values = more curved
        else:
            curvature = 0.0

        curvatures.append(curvature)

    # Pad curvatures for first and last points
    curvatures = [0.0] + curvatures + [0.0]
    curvatures = np.array(curvatures)

    # Apply adaptive smoothing
    smoothed_vectors = vectors.copy()
    for i in range(1, len(vectors) - 1):
        if curvatures[i] > curvature_threshold:
            # High curvature region - apply more aggressive smoothing
            window = min(5, len(vectors) - 1)
            start_idx = max(0, i - window // 2)
            end_idx = min(len(vectors), i + window // 2 + 1)

            # Average nearby vectors
            local_vectors = vectors[start_idx:end_idx]
            smoothed_vectors[i] = np.mean(local_vectors, axis=0)

            # Normalize
            norm = np.linalg.norm(smoothed_vectors[i])
            if norm > MoLibConstant.EPSILON_8:
                smoothed_vectors[i] /= norm

    return smoothed_vectors


def apply_multi_pass_smoothing(
    vectors: np.ndarray, num_passes: int = 3, methods: tuple = ("gaussian", "savitzky", "adaptive")
):
    """
    Apply multiple passes of different smoothing methods for ultra-smooth results.

    Args:
        vectors: Array of vectors to smooth (N, 3)
        num_passes: Number of smoothing passes
        methods: List of smoothing methods to apply

    Returns:
        Smoothed vectors array (N, 3)
    """
    smoothed_vectors = vectors.copy()

    for pass_num in range(num_passes):
        for method in methods:
            if method == "gaussian":
                smoothed_vectors = apply_gaussian_smoothing(smoothed_vectors, sigma=1.5)
            elif method == "savitzky":
                smoothed_vectors = apply_savitzky_golay_smoothing(
                    smoothed_vectors, window_length=11, polyorder=3
                )
            elif method == "adaptive":
                smoothed_vectors = apply_adaptive_smoothing(
                    smoothed_vectors, curvature_threshold=0.05
                )

    return smoothed_vectors
