"""Affine maps, homographies and pinhole cameras of PGA. Port of ``PGaProjectiveMap``."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from ..kernels.utils import real_array
from ..outermorphisms import Outermorphism
from ._vectors import vec


class CameraParameters(NamedTuple):
    """The parts of a camera ``(u, 1) ∝ K (R x + t)``."""

    calibration: np.ndarray
    """The upper triangular matrix K, with a positive diagonal and the last number 1."""
    rotation: np.ndarray
    """The orthogonal matrix R. Its determinant is 1 for a camera of the three-dimensional space."""
    translation: np.ndarray
    """The vector t."""


class PGaProjectiveMap:
    """A map of points between two Euclidean spaces that takes flats to flats, such as an affine map or a camera.

    The matrix A maps the homogeneous coordinates (x, 1) of a point. A rigid motion is also a motor, which is the better choice for it.
    Affine maps, homographies and cameras are not versors, so they are outermorphisms here. The methods of
    :class:`~nuga.geometry.PGaGeometricSpace` create them.

    PGA has two forms of a flat. In the main form the vectors are planes, and :meth:`map_flat` maps the blades of ``point``, ``line``,
    ``hyper_plane`` and ``flat``. In the dual form the vectors are points, and :meth:`map_dual_flat` maps the blades of ``dual_point``,
    ``dual_line``, ``dual_hyper_plane`` and ``dual_flat``. Both keep the join of flats. The weight of an image point is multiplied by its
    homogeneous coordinate, which is the depth for a camera.
    """

    def __init__(self, input_space, output_space, matrix) -> None:
        self.input_space = input_space
        self.output_space = output_space
        self.outermorphism = Outermorphism.from_matrix(input_space.galilean_space_base, matrix, output_space.galilean_space_base)
        """The map of the dual form, whose vectors are homogeneous points."""

    @property
    def matrix(self) -> np.ndarray:
        """The read-only matrix A."""
        return self.outermorphism.matrix

    @property
    def is_affine(self) -> bool:
        """True if finite points have finite images."""
        last = self.matrix[-1]
        return bool(np.all(last[:-1] == 0.0) and last[-1] != 0.0)

    # ------------------------------------------------------------------------------------------------------ points

    def map_points(self, points) -> np.ndarray:
        """The images of the rows of a matrix, or of one point."""
        x = real_array(points)
        rows = np.atleast_2d(x)
        n = self.matrix.shape[1] - 1
        if rows.ndim != 2 or rows.shape[1] != n:
            raise ValueError(f"expected rows of {n} numbers")
        h = rows @ self.matrix[:, :n].T + self.matrix[:, n]
        if np.any(np.abs(h[:, -1]) <= self.input_space.tolerances.zero * np.linalg.norm(h, axis=1)):
            raise ValueError("the image of a point lies at infinity")
        y = h[:, :-1] / h[:, -1:]
        return y[0] if x.ndim == 1 else y

    def depths(self, points) -> np.ndarray:
        """The last homogeneous coordinate of the image of each point. A camera sees a point if its depth is positive."""
        x = np.atleast_2d(real_array(points))
        return x @ self.matrix[-1, :-1] + self.matrix[-1, -1]

    # ------------------------------------------------------------------------------------------------------- flats

    def map_flat(self, flat):
        """The image of a point, line or other flat in the main form, where vectors are planes."""
        image = self.outermorphism(flat.hodge_dual())
        return self.output_space.galilean_space_base.scalar_zero() if _is_zero(image) else image.hodge_undual()

    def map_dual_flat(self, dual_flat):
        """The image of a flat in the dual form, where vectors are points."""
        return self.outermorphism(dual_flat)

    def pull_back_flat(self, flat):
        """All points whose image lies in a flat, in the main form: the line of sight of an image point, or the plane of an image line."""
        return self.outermorphism.transpose()(flat)

    def pull_back_dual_flat(self, dual_flat):
        """All points whose image lies in a flat, in the dual form."""
        image = self.outermorphism.transpose()(dual_flat.hodge_undual())
        return self.input_space.galilean_space_base.scalar_zero() if _is_zero(image) else image.hodge_dual()

    def center(self) -> np.ndarray:
        """The centre of a camera, which is the only point without an image."""
        kernel = self.outermorphism.kernel()
        if kernel.subspace_dimensions != 1:
            raise ValueError("Only a camera has a centre.")
        c = kernel.basis_matrix[:, 0]
        if abs(c[-1]) <= self.input_space.tolerances.zero:
            raise ValueError("The centre lies at infinity, so this is a parallel projection.")
        return c[:-1] / c[-1]

    # ------------------------------------------------------------------------------------------------------- parts

    def linear_part(self) -> Outermorphism:
        """The matrix L of an affine map ``x ↦ L x + t``, as a map between the Euclidean spaces.

        Its stretches, polar decomposition and pseudoinverse exist, but not those of the whole map, because the metric of PGA is
        degenerate."""
        if not self.is_affine:
            raise ValueError("Only an affine map has a linear part.")
        a = self.matrix
        return Outermorphism.from_matrix(self.input_space.euclidean_space_base, a[:-1, :-1] / a[-1, -1], self.output_space.euclidean_space_base)

    def camera_parameters(self) -> CameraParameters:
        """The calibration K, the rotation R and the translation t of a camera, for example of a fitted one."""
        p = self.matrix
        n = p.shape[0]
        if p.shape[1] != n + 1:
            raise ValueError("Only a camera has a calibration.")
        size = float(np.linalg.norm(p))
        p = p / size
        if np.linalg.det(p[:, :n]) < 0.0 and n % 2:
            p = -p
        # The factorization M = K R comes from the QR factorization of the matrix with the opposite order of rows and columns.
        q, r = np.linalg.qr(p[::-1, :n].T)
        k, rotation = r.T[::-1, ::-1], q.T[::-1]
        signs = np.where(np.diag(k) < 0.0, -1.0, 1.0)
        k, rotation = k * signs, signs[:, None] * rotation
        if np.min(np.diag(k)) <= self.input_space.tolerances.rank * np.max(np.abs(k)):
            raise ValueError("This camera is a parallel projection, which has no calibration matrix.")
        return CameraParameters(k / k[-1, -1], rotation, np.linalg.solve(k, p[:, n]))

    def try_to_motor(self):
        """The versor with the same effect on points, or None if the map is not a rigid motion or reflection."""
        if not self.is_affine or self.matrix.shape[0] != self.matrix.shape[1]:
            return None
        linear = self.linear_part()
        if not linear.is_isometry():
            return None
        t = self.matrix[:-1, -1] / self.matrix[-1, -1]
        return self.output_space.translation(t).compose(self.output_space.euclidean_rotation(linear.matrix))

    def interpolate(self, other: "PGaProjectiveMap", t: float) -> "PGaProjectiveMap":
        """The affine map between this one at ``t = 0`` and another one at ``t = 1``. See :meth:`Outermorphism.interpolate`."""
        if not (self.is_affine and other.is_affine):
            raise ValueError("Only affine maps can be interpolated, because the matrix of a homography has no fixed factor.")
        f, g = (Outermorphism.from_matrix(m.input_space.galilean_space_base, m.matrix / m.matrix[-1, -1],
                                          m.output_space.galilean_space_base) for m in (self, other))
        a = np.array(f.interpolate(g, t).matrix)
        a[-1] = np.append(np.zeros(a.shape[1] - 1), 1.0)
        return PGaProjectiveMap(self.input_space, self.output_space, a)

    # -------------------------------------------------------------------------------------------------- operations

    def compose(self, first: "PGaProjectiveMap") -> "PGaProjectiveMap":
        """The map "first ``first``, then this one"."""
        if first.matrix.shape[0] != self.matrix.shape[1]:
            raise ValueError("The output space of the first map must be the input space of the second one.")
        return PGaProjectiveMap(first.input_space, self.output_space, self.matrix @ first.matrix)

    def __matmul__(self, other):
        return self.compose(other) if isinstance(other, PGaProjectiveMap) else NotImplemented

    def inverse(self) -> "PGaProjectiveMap":
        """The inverse map. Raises ``ValueError`` if there is none."""
        return PGaProjectiveMap(self.output_space, self.input_space, self.outermorphism.inverse().matrix)

    def __repr__(self) -> str:
        return f"PGaProjectiveMap({self.matrix.shape[1] - 1} -> {self.matrix.shape[0] - 1})"


def _is_zero(blade) -> bool:
    return (blade.value if getattr(blade, "is_tangent", False) else blade).is_zero()


def affine_matrix(n: int, linear, translation, rows: int | None = None) -> np.ndarray:
    """The matrix ``[[L, t], [0, 1]]``."""
    a = np.eye(n) if linear is None else real_array(linear)
    if a.ndim != 2 or a.shape[1] != n or (rows is not None and a.shape[0] != rows):
        raise ValueError("The linear part must have one column for each input dimension and one row for each output dimension.")
    t = np.zeros(a.shape[0]) if translation is None else vec(translation, a.shape[0])
    return np.vstack([np.column_stack([a, t]), np.append(np.zeros(n), 1.0)])


__all__ = ["CameraParameters", "PGaProjectiveMap"]
