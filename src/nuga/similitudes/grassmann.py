"""Port of ``GrassmannSimilitude``: a scaled versor ``s * H(n_0) H(n_1) ... H(n_{k-1})``
of a Grassmann space (M = I), with ``H(n) = I - 2 n n^T / n^T n``.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from ..kernels import accuracy as A
from ..kernels import utils as U

if TYPE_CHECKING:  # pragma: no cover
    from ..bivectors.grassmann import GrassmannBivector
    from ..spaces.grassmann import GrassmannSpace
    from ..subspaces.grassmann import GrassmannSubspace


def scale_normals(normals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale each normal by a power of two (exactly) so its largest entry is in [1, 2);
    returns ``(scaled normals, compensated squared norms)``."""
    k = normals.shape[1]
    unit = np.empty_like(normals)
    norms_sq = np.empty(k)
    for r in range(k):
        col = normals[:, r]
        m = float(np.max(np.abs(col))) if col.size else 0.0
        if not m > 0.0:
            raise RuntimeError(f"Normal vector at index {r} is zero. Reflections along zero vectors are undefined.")
        e = math.frexp(m)[1] - 1
        unit[:, r] = np.ldexp(col, -e)
        norms_sq[r] = A.compensated_dot(unit[:, r], unit[:, r])
    return unit, norms_sq


class GrassmannSimilitude:
    """A similitude of a Grassmann space: reflection normals plus a scaling factor."""

    def __init__(self, space: "GrassmannSpace", normal_vectors, scaling_factor: float = 1.0) -> None:
        if not math.isfinite(scaling_factor):
            raise ValueError("Scaling factor must be finite.")
        n = space.dimensions
        m = U.real_array(normal_vectors, copy=True)
        if m.size == 0 and m.ndim != 2:  # keep the row count of an empty 2-D matrix so the row check applies
            m = np.zeros((n, 0))
        if m.ndim == 1:
            m = m.reshape(-1, 1)
        if m.shape[0] != n:
            raise ValueError(f"Normal vectors matrix has {m.shape[0]} rows but the space has {n} dimensions.")
        if not np.all(np.isfinite(m)):
            raise RuntimeError("Normal vector contains NaN/Infinity.")
        m.setflags(write=False)
        self._space = space
        self._normals = m
        self._scale = float(scaling_factor)
        self._unit, self._norms_sq = scale_normals(m)
        self._conormals = self._unit

    # ---------------------------------------------------------------- properties

    @property
    def base_space(self) -> "GrassmannSpace":
        return self._space

    @property
    def tolerances(self):
        return self._space.tolerances

    @property
    def reflection_vectors_matrix(self) -> np.ndarray:
        return self._normals

    @property
    def scaling_factor(self) -> float:
        return self._scale

    @property
    def space_dimensions(self) -> int:
        return self._normals.shape[0]

    @property
    def count(self) -> int:
        return self._normals.shape[1]

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, i: int) -> np.ndarray:
        return self._normals[:, i].copy()

    def __iter__(self):
        for j in range(self.count):
            yield self._normals[:, j].copy()

    @property
    def is_proper_rotation(self) -> bool:
        return self.count % 2 == 0

    # ------------------------------------------------------------------ operators

    def __mul__(self, other: "GrassmannSimilitude") -> "GrassmannSimilitude":
        if getattr(other, "is_tangent", False):  # nuga.calculus.spaces handles these
            return NotImplemented
        return self.compose(other)

    def __truediv__(self, other: "GrassmannSimilitude") -> "GrassmannSimilitude":
        if getattr(other, "is_tangent", False):  # nuga.calculus.spaces handles these
            return NotImplemented
        return self.compose(other.get_inverse())

    # --------------------------------------------------------------------- maps

    def _map_columns(self, m: np.ndarray, scale: float) -> np.ndarray:
        return A.map_columns(m, self._unit, self._conormals, self._norms_sq, scale)

    def get_reflection_vectors_matrix(self) -> np.ndarray:
        return self._normals.copy()

    def get_reflection_vector(self, i: int) -> np.ndarray:
        return self._normals[:, i].copy()

    def map_vector(self, vector) -> np.ndarray:
        v = U.as_vector(vector, self.space_dimensions)
        return A.apply_versor_in_place(v, self._unit, self._conormals, self._norms_sq, self._scale)

    def map_column_vectors(self, m) -> np.ndarray:
        x = U.as_matrix(m, self.space_dimensions)
        return self._map_columns(x, self._scale)

    def get_isometry_matrix(self) -> np.ndarray:
        return self._map_columns(np.eye(self.space_dimensions), 1.0)

    def get_similarity_matrix(self) -> np.ndarray:
        r = self.get_isometry_matrix()
        return r if self._scale == 1.0 else r * self._scale

    # -------------------------------------------------------------- predicates

    def is_rotation(self) -> bool:
        return abs(self._scale - 1.0) <= self.tolerances.zero and self.is_scaled_rotation()

    def is_scaled_rotation(self) -> bool:
        return self._scale > 0.0 and math.isfinite(self._scale) and self.is_in_identity_component()

    def is_in_identity_component(self) -> bool:
        return self.count % 2 == 0

    def has_bivector_logarithm(self) -> bool:
        return self.is_scaled_rotation()

    def get_primary_rotation_angle(self) -> float:
        if self.count % 2:
            return math.nan
        n = self.space_dimensions
        if n <= 1:
            return 0.0
        if n <= 3:
            r = self.get_isometry_matrix()
            if n == 2:
                return abs(math.atan2(0.5 * (r[1, 0] - r[0, 1]), 0.5 * (r[0, 0] + r[1, 1])))
            sx = r[2, 1] - r[1, 2]
            sy = r[0, 2] - r[2, 0]
            sz = r[1, 0] - r[0, 1]
            s = 0.5 * math.sqrt(sx * sx + sy * sy + sz * sz)
            c = 0.5 * (r[0, 0] + r[1, 1] + r[2, 2] - 1.0)
            return math.atan2(s, c)
        try:
            b = self.get_logarithm_matrix()
            return float(np.linalg.svd(b, compute_uv=False)[0])
        except (RuntimeError, ValueError):
            return math.pi

    # ---------------------------------------------------------------- logarithm

    def get_logarithm_matrix(self) -> np.ndarray:
        if not self.is_scaled_rotation():
            raise RuntimeError(
                "A real bivector logarithm needs a positive scaling factor and a transformation in the identity component."
            )
        return self._space.bivector_matrix_from_rotor_matrix(self.get_isometry_matrix())

    def get_logarithm_bivector(self) -> "GrassmannBivector":
        return self._space.bivector(self.get_logarithm_matrix())

    # ------------------------------------------------------------- hyperplanes

    def get_reflection_hyperplane(self, index: int) -> "GrassmannSubspace":
        return self._space.subspace(self._normals[:, index : index + 1]).ga_undual()

    def get_reflection_hyperplanes(self) -> list["GrassmannSubspace"]:
        return [self.get_reflection_hyperplane(i) for i in range(self.count)]

    def normalize_reflections(self) -> "GrassmannSimilitude":
        return self._space.similitude(self._unit / np.sqrt(self._norms_sq), self._scale)

    def reflect_in_hyperplane(self, normal) -> "GrassmannSimilitude":
        nv = U.as_vector(normal, self.space_dimensions)
        refl = self._space.similitude(nv.reshape(-1, 1), 1.0)
        return self._space.similitude(refl._map_columns(self._normals, 1.0), self._scale)

    def reflect_in_subspace(self, subspace: "GrassmannSubspace") -> "GrassmannSimilitude":
        if not self._space.is_same_metric(subspace.base_space):
            raise ValueError("Subspace must belong to the same metric space.")
        k = subspace.subspace_dimensions
        if k == 0 or k == self.space_dimensions:
            return self._space.similitude(self._normals, self._scale)
        return self._space.similitude(subspace.reflect_column_vectors(self._normals), self._scale)

    def with_scaling_factor(self, s: float) -> "GrassmannSimilitude":
        return self._space.similitude(self._normals, s)

    # ------------------------------------------------------------ object maps

    def map_subspace(self, subspace: "GrassmannSubspace") -> "GrassmannSubspace":
        if not self._space.is_same_metric(subspace.base_space):
            raise ValueError("Subspace must belong to the same metric space.")
        b = subspace.basis_matrix
        k = b.shape[1]
        if k > 0 and self._scale == 0.0:
            return self._space.scalar_zero()
        mapped = self.map_column_vectors(b)
        # The map is invertible, so no column length may count as zero.
        return subspace._from_linear_image(mapped, subspace.weight, 0.0)

    def map_bivector(self, bivector: "GrassmannBivector") -> "GrassmannBivector":
        if not self._space.is_same_metric(bivector.base_space):
            raise ValueError("Bivector must belong to the same metric space.")
        c = A.map_bivector(bivector.coefficients_matrix, self._unit, self._conormals, self._norms_sq, self._scale)
        return self._space.bivector(c)

    def map_similitude(self, transformation: "GrassmannSimilitude") -> "GrassmannSimilitude":
        if not self._space.is_same_metric(transformation._space):
            raise ValueError("Different metrics")
        if self._scale == 0.0:
            raise ZeroDivisionError("The similitude has a zero scaling factor and is not invertible.")
        mapped = self._map_columns(transformation._normals, 1.0)
        return self._space.similitude(mapped, transformation._scale)

    def compose(self, other: "GrassmannSimilitude") -> "GrassmannSimilitude":
        if not self._space.is_same_metric(other._space):
            raise ValueError("Cannot compose maps from different metric spaces.")
        return self._space.similitude(np.hstack([self._normals, other._normals]), self._scale * other._scale)

    def get_inverse(self) -> "GrassmannSimilitude":
        if self._scale == 0.0:
            raise ZeroDivisionError("The similitude has a zero scaling factor and is not invertible.")
        return self._space.similitude(self._normals[:, ::-1].copy(), 1.0 / self._scale)

    # ------------------------------------------------------------- eigen-structure

    def _is_real_eigenvalue(self, lam: complex) -> bool:
        return abs(lam.imag) <= self.tolerances.zero * max(1.0, abs(lam))

    def get_standard_eigenspaces(self):
        return self._space.get_standard_eigenspaces(self.get_isometry_matrix())

    def get_generalized_eigenspaces(self):
        return self._space.get_generalized_eigenspaces(self.get_isometry_matrix())

    def get_invariant_vector_subspaces(self) -> list["GrassmannSubspace"]:
        out = []
        for lam, sub in self.get_standard_eigenspaces().items():
            if not self._is_real_eigenvalue(lam):
                continue
            if sub.subspace_dimensions > 1:
                out.extend(sub.basis_vectors_as_subspaces())
            else:
                out.append(sub)
        return out

    def _split_into_invariant_planes(self, mapm: np.ndarray, basis: np.ndarray, planes: list) -> None:
        n, m = basis.shape
        tol = self.tolerances
        seed_tol = max(n * U.MACHINE_EPSILON, tol.rank)
        seeds = [basis[:, c].copy() for c in range(m)]
        for it in range(m // 2):
            norms = [float(np.linalg.norm(s)) for s in seeds]
            idx = int(np.argmax(norms))
            best = norms[idx]
            if not best > seed_tol:
                raise RuntimeError("Could not split the eigenspace into invariant planes (dependent basis).")
            u1 = seeds[idx] / best
            y = mapm @ u1
            yn = float(np.linalg.norm(y))
            u2 = y.copy()
            for _ in range(2):
                u2 = u2 - u1 * np.dot(u1, u2)
            u2n = float(np.linalg.norm(u2))
            if not u2n > seed_tol * yn:
                raise RuntimeError("Degenerate invariant plane (x and Ax are parallel).")
            u2 = u2 / u2n
            au2 = mapm @ u2
            res = au2 - u1 * np.dot(u1, au2) - u2 * np.dot(u2, au2)
            if not np.linalg.norm(res) <= tol.geometric * max(float(np.linalg.norm(au2)), yn):
                raise RuntimeError("The eigenspace is not semisimple; it has no splitting into invariant planes.")
            planes.append(self._space.subspace(np.column_stack([u1, u2]), 1.0, True))
            for c in range(m):
                s = seeds[c]
                for _ in range(2):
                    s = s - u1 * np.dot(u1, s)
                    s = s - u2 * np.dot(u2, s)
                seeds[c] = s

    def get_invariant_bivector_subspaces(self) -> list["GrassmannSubspace"]:
        planes: list = []
        iso = self.get_isometry_matrix()
        for lam, sub in self._space.get_standard_eigenspaces(iso).items():
            if self._is_real_eigenvalue(lam):
                continue
            d = sub.subspace_dimensions
            if d % 2:
                raise RuntimeError("Complex eigenvalue subspace must be even-dimensional.")
            if d == 2:
                planes.append(sub)
                continue
            self._split_into_invariant_planes(iso, sub.basis_matrix, planes)
        return planes

    def get_eigenvectors(self) -> list[tuple[complex, np.ndarray]]:
        result = []
        mat = self.get_isometry_matrix()
        for lam, sub in self._space.get_standard_eigenspaces(mat).items():
            b = sub.basis_matrix
            if self._is_real_eigenvalue(lam):
                for i in range(b.shape[1]):
                    result.append((lam, b[:, i].copy()))
                continue
            if b.shape[1] % 2:
                raise RuntimeError("Expected an even-dimensional subspace for complex eigenvalues.")
            if b.shape[1] == 2:
                plane_bases = [b]
            else:
                planes: list = []
                self._split_into_invariant_planes(mat, b, planes)
                plane_bases = [p.basis_matrix for p in planes]
            for lb in plane_bases:
                r = lb.T @ mat @ lb
                r11, r12, r21, r22 = r[0, 0], r[0, 1], r[1, 0], r[1, 1]
                a = 0.5 * (r11 + r22)
                h = 0.5 * (r11 - r22)
                bb = math.sqrt(max(0.0, -math.fma(h, h, r12 * r21)))
                if abs(r12) >= abs(r21):
                    vr = np.array([r12, -h])
                    vi = np.array([0.0, bb])
                else:
                    vr = np.array([h, r21])
                    vi = np.array([bb, 0.0])
                nrm = math.sqrt(float(vr @ vr + vi @ vi))
                if nrm > 0:
                    vr, vi = vr / nrm, vi / nrm
                result.append((complex(a, bb), lb @ vr))
                result.append((complex(a, -bb), lb @ vi))
        return result

    def is_invariant_subspace(self, subspace: "GrassmannSubspace") -> bool:
        if not self._space.is_same_metric(subspace.base_space):
            raise ValueError("Subspace must belong to the same metric space.")
        k, n = subspace.subspace_dimensions, self.space_dimensions
        if k == 0 or k == n:
            return True
        q = subspace.basis_matrix
        mq = self._map_columns(q, 1.0)
        rej = mq - q @ (q.T @ mq)
        return float(np.linalg.norm(rej)) <= self.tolerances.geometric * float(np.linalg.norm(mq))

    def __repr__(self) -> str:
        return f"GrassmannSimilitude(n={self.space_dimensions}, reflections={self.count}, scale={self._scale:g})"
