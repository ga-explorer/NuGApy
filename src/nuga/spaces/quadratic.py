"""Port of ``Spaces/QuadraticSpace.cs``: the generic layer shared by the Euclidean, Canonical,
Sylvester and Witt spaces (C# ``QuadraticSpace<TSpace, TSubspace, TBivector, TSimilitude>``).

Concrete spaces supply the subspace/bivector/similitude constructors and the metric products;
this class supplies the blade factories, bivector conversions, similitudes from blades
(:mod:`PlaneExponential <nuga.bivectors.plane_exponential>`), eigenspaces and random generators.
"""

from __future__ import annotations

import math
from abc import abstractmethod

import numpy as np

from ..bivectors.plane_exponential import PlaneExponential, PlaneExponentialKind
from ..kernels import linalg as la
from ..kernels import utils as U
from ._factories import BladeFactoryMixin, EigenspaceMixin
from .quadratic_base import QuadraticSpaceBase

RANDOM_NORMAL_CONDITIONING_RATIO = 1e-2
RANDOM_NORMAL_MAX_DRAWS = 100
RANDOM_SIMILITUDE_MAX_RESTARTS = 50


class QuadraticSpace(QuadraticSpaceBase, BladeFactoryMixin, EigenspaceMixin):
    # ------------------------------------------------------------------ representation hooks
    @abstractmethod
    def is_same_metric(self, metric) -> bool: ...

    def to_euclidean_space(self):
        if not self.is_euclidean:
            raise RuntimeError("The metric is not Euclidean.")
        from .euclidean import EuclideanQuadraticSpace

        return EuclideanQuadraticSpace.euclidean(self.dimensions, self.tolerances)

    @abstractmethod
    def to_sylvester_space(self, orthogonal_matrix=None): ...

    @abstractmethod
    def scalar(self, weight: float = 1.0): ...

    @abstractmethod
    def pseudoscalar(self, weight: float = 1.0): ...

    @abstractmethod
    def _create_subspace(self, basis, weight: float, assume_orthonormal: bool): ...

    @abstractmethod
    def bivector_from_coefficients_matrix(self, coefficient_matrix): ...

    @abstractmethod
    def similitude(self, normal_vectors, scaling_factor: float = 1.0): ...

    @abstractmethod
    def similitude_from_bivector_coefficients_matrix(self, bivector): ...

    @abstractmethod
    def similitude_from_bivector_isometry_generator_matrix(self, bivector): ...

    @abstractmethod
    def similitude_from_isometry_matrix(self, matrix, scaling_factor: float): ...

    @abstractmethod
    def get_invariant_eigenspaces(self, linear_map) -> dict: ...

    # ------------------------------------------------------------------------- bivectors
    def bivector(self, coefficient_matrix):
        return self.bivector_from_coefficients_matrix(coefficient_matrix)

    def bivector_from_isometry_generator_matrix(self, ig_matrix):
        return self.bivector_from_coefficients_matrix(self.bivector_coefficients_from_isometry_generator_matrix(ig_matrix))

    def bivector_from_rotor_matrix(self, rotor):
        return self.bivector_from_coefficients_matrix(self.bivector_coefficients_matrix_from_rotor_matrix(rotor))

    def bivector_from_rotor_similitude(self, similitude):
        if not similitude.is_proper_rotation:
            raise ValueError("Similitude must be a proper rotation to be mapped to a bivector.")
        generator = similitude.get_logarithm_matrix()
        return self.bivector_from_coefficients_matrix(self.bivector_coefficients_from_isometry_generator_matrix(generator))

    def zero_bivector(self):
        return self.bivector_from_coefficients_matrix(np.zeros((self.dimensions, self.dimensions)))

    def bivector_from_outer_product(self, a, b):
        a = U.as_vector(a)
        b = U.as_vector(b)
        if a.shape[0] != self.dimensions or b.shape[0] != self.dimensions:
            raise ValueError("Vector dimensions must match the space dimensions.")
        return self.bivector_from_coefficients_matrix(np.outer(a, b) - np.outer(b, a))

    def bivector_from_subspace(self, subspace):
        if subspace.subspace_dimensions != 2:
            raise ValueError("Subspace must be exactly grade 2 (a 2-blade) to be converted to a bivector.")
        u = subspace.basis_matrix[:, 0]
        v = subspace.basis_matrix[:, 1]
        return self.bivector_from_coefficients_matrix((np.outer(u, v) - np.outer(v, u)) * subspace.weight)

    def bivector_from_subspace_sum(self, blades):
        result = self.zero_bivector()
        for blade in blades:
            result = result + self.bivector_from_subspace(blade)
        return result

    # ------------------------------------------------------------------------- similitudes
    def similitude_from_bivector_matrix(self, bivector):
        """Alias of :meth:`similitude_from_bivector_isometry_generator_matrix` (Grassmann naming).

        The argument is the isometry generator ``L = C·M`` (metric skew-symmetric), not the coefficient
        matrix ``C``. The two coincide only for the identity metric; for a coefficient matrix use
        :meth:`similitude_from_bivector_coefficients_matrix`.
        """
        return self.similitude_from_bivector_isometry_generator_matrix(bivector)

    def similitude_from_similarity_matrix(self, matrix):
        a = U.as_matrix(matrix)
        n = self.dimensions
        if a.shape != (n, n):
            raise ValueError("Matrix must be square and match the space dimensions.")
        s2 = self.estimate_similarity_scale_squared(a)
        if not math.isfinite(s2) or not s2 > 0.0:
            raise ValueError("Matrix is not a similarity of this metric (s² is not positive).")
        scale = math.sqrt(s2)
        isometry = a if scale == 1.0 else a / scale
        return self.similitude_from_isometry_matrix(isometry, scale)

    def similitude_from_bivector(self, bivector, scaling_factor: float = 1.0):
        """exp of a grade-2 blade (``s·exp(L)``), or of a bivector object (coefficients matrix)."""
        if hasattr(bivector, "coefficients_matrix") and not hasattr(bivector, "subspace_dimensions"):
            # A1: honour the caller's scaling factor. The coefficient-matrix factories take no
            # scaling factor, so it is applied to the resulting similitude.
            if not math.isfinite(scaling_factor):
                raise ValueError("Scaling factor must be finite.")
            if not self.is_same_metric(bivector.base_space):
                raise ValueError("Bivector must belong to the same metric space.")
            similitude = self.similitude_from_bivector_coefficients_matrix(bivector.coefficients_matrix)
            return similitude if scaling_factor == 1.0 else similitude.with_scaling_factor(scaling_factor)
        if bivector.subspace_dimensions != 2:
            raise RuntimeError("Bivector must have exactly grade 2.")
        if not math.isfinite(scaling_factor):
            raise ValueError("Scaling factor must be finite.")
        weight = bivector.weight
        if not math.isfinite(weight):
            raise ValueError("Bivector weight must be finite.")
        if weight == 0.0:
            return self.identity_similitude(scaling_factor)

        n = self.dimensions
        basis = bivector.basis_matrix
        u = np.array(basis[:, 0], dtype=np.float64)
        v = np.array(basis[:, 1], dtype=np.float64)
        g11 = self.inner_product(u, u)
        g12 = self.inner_product(u, v)
        g22 = self.inner_product(v, v)
        euclidean_scale = U.dot(u, u) + U.dot(v, v)
        plane = PlaneExponential.analyze(g11, g12, g22, euclidean_scale, self.metric_entry_scale, weight)

        if plane.kind is PlaneExponentialKind.IDENTITY:
            return self.identity_similitude(scaling_factor)
        if plane.kind is PlaneExponentialKind.REFLECTION_PAIR:
            normals = np.column_stack([plane.n1u * u + plane.n1v * v, plane.n2u * u + plane.n2v * v])
            return self.similitude(normals, scaling_factor)
        rotor = self._plane_exponential_matrix(u, v, g11, g12, g22, weight, plane.f1, plane.f2)
        return self.similitude_from_isometry_matrix(rotor, scaling_factor)

    def identity_similitude(self, scaling_factor: float = 1.0):
        return self.similitude(np.zeros((self.dimensions, 0)), scaling_factor)

    def _plane_exponential_matrix(self, u, v, g11, g12, g22, weight, f1, f2) -> np.ndarray:
        mu = self.get_metric_weighted_vector(u)
        mv = self.get_metric_weighted_vector(v)
        a1 = f1 * weight
        a2 = f2 * weight * weight
        p = a1 * mv + a2 * (g12 * mv - g22 * mu)
        q = -a1 * mu - a2 * (g11 * mv - g12 * mu)
        return np.eye(self.dimensions) + np.outer(u, p) + np.outer(v, q)

    # --------------------------------------------------------------------------- random
    def _try_random_orthogonal_normals(self, rng: np.random.Generator, k: int):
        dim = self.dimensions
        normals = np.zeros((dim, k))
        norm_sqs = np.zeros(k)
        for i in range(k):
            valid = False
            for _ in range(RANDOM_NORMAL_MAX_DRAWS):
                v = rng.random(dim) * 2.0 - 1.0
                for _ in range(2):
                    for j in range(i):
                        vj = normals[:, j]
                        tau = self.inner_product(v, vj) / norm_sqs[j]
                        v = v - tau * vj
                sq_norm = self.norm_squared(v)
                euclidean_norm = math.sqrt(U.dot(v, v))
                weighted_norm = float(np.linalg.norm(self.get_metric_weighted_vector(v)))
                if not euclidean_norm > 0.0 or not abs(sq_norm) > RANDOM_NORMAL_CONDITIONING_RATIO * euclidean_norm * weighted_norm:
                    continue
                normals[:, i] = v * (1.0 / math.sqrt(abs(sq_norm)))
                norm_sqs[i] = self.norm_squared(normals[:, i])
                valid = True
                break
            if not valid:
                return None
        return normals

    def random_similitude(self, rng: np.random.Generator, k: int, scale: float = 1.0):
        dim = self.dimensions
        if k < 1 or k > dim:
            raise ValueError("k must be between 1 and the space dimensions.")
        rank = self.metric_rank
        if k > rank:
            raise ValueError(f"A metric of rank {rank} has at most {rank} mutually orthogonal non-null vectors (k = {k}).")
        for _ in range(RANDOM_SIMILITUDE_MAX_RESTARTS):
            normals = self._try_random_orthogonal_normals(rng, k)
            if normals is not None:
                return self.similitude(normals, scale)
        raise RuntimeError("Failed to generate well-conditioned, mutually metric-orthogonal non-null normals.")

    def random_scalar(self, rng: np.random.Generator, min_value: float = -1.0, max_value: float = 1.0):
        return self.scalar(float(rng.uniform(min_value, max_value)))

    def random_vector(self, rng: np.random.Generator, min_value: float = -1.0, max_value: float = 1.0):
        w = float(rng.uniform(min_value, max_value))
        return self.vector(la.random_vector(rng, self.dimensions, w))

    def random_bivector_subspace(self, rng: np.random.Generator, min_value: float = -1.0, max_value: float = 1.0):
        w = float(rng.uniform(min_value, max_value))
        return self._create_subspace(la.random_orthogonal_matrix(rng, self.dimensions, 2), w, True)

    def random_hyperplane(self, rng: np.random.Generator, min_value: float = -1.0, max_value: float = 1.0):
        w = float(rng.uniform(min_value, max_value))
        return self.hyperplane_from_euclidean_normal(la.random_vector(rng, self.dimensions, 1.0), w)

    def random_subspace(self, grade: int, rng: np.random.Generator, min_value: float = -1.0, max_value: float = 1.0):
        if grade < 0 or grade > self.dimensions:
            raise ValueError("grade")
        w = float(rng.uniform(min_value, max_value))
        if grade == 0:
            return self.scalar(w)
        if grade == 1:
            return self.vector(la.random_vector(rng, self.dimensions, w))
        return self._create_subspace(la.random_orthogonal_matrix(rng, self.dimensions, grade), w, True)

    def random_bivector(self, rng: np.random.Generator, min_value: float = -1.0, max_value: float = 1.0):
        return self.bivector_from_coefficients_matrix(la.random_skew_matrix(rng, self.dimensions, min_value, max_value))

    # ----------------------------------------------------------------------------- text
    def to_ga_text(self, vector, basis_subscripts=None) -> str:
        return self.vector(vector).to_ga_text(basis_subscripts)

    def to_ga_latex(self, vector, basis_subscripts=None) -> str:
        return self.vector(vector).to_ga_latex(basis_subscripts)
