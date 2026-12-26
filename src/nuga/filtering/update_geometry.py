"""The update of the linear filter as a projection of vectors."""

from __future__ import annotations

import math

import numpy as np

from ..spaces.euclidean import EuclideanQuadraticSpace
from .covariance import Covariance


class UpdateGeometry:
    """A linear measurement as vectors and a blade of a Euclidean space.

    Each random number of the problem with variance 1 is an axis of :attr:`space`: first those of the state, then those of the
    noise. A random variable with mean 0 is a vector, and the covariance of two variables is their inner product. The
    measured variables span :attr:`measurement_blade`. The best estimate of the state is the projection on this blade, the
    error of the estimate is the rejection, and the weight of the blade is the root of the determinant of the innovation
    covariance.

    This view is for teaching and for checks. :class:`~nuga.filtering.linear.LinearKalmanFilter` gives the same numbers.
    """

    def __init__(self, mean, covariance, measured, matrix, noise) -> None:
        self.mean = np.array(mean, dtype=np.float64).reshape(-1)
        z = np.array(measured, dtype=np.float64).reshape(-1)
        h = np.asarray(matrix, dtype=np.float64).reshape(z.size, self.mean.size)
        p, r = Covariance.of(covariance, self.mean.size), Covariance.of(noise, z.size)
        if not p.is_finite:
            raise ValueError("a state with unknown directions has no finite vectors")
        k = p.root.shape[1]
        self.space = EuclideanQuadraticSpace.euclidean(k + r.root.shape[1])
        self.state_vectors = np.hstack([p.root, np.zeros((self.mean.size, r.root.shape[1]))])
        """One row for each coordinate of the state."""
        self.measurement_vectors = np.hstack([h @ p.root, r.root])
        """One row for each measured number."""
        self.innovation = z - h @ self.mean
        self.measurement_blade = self.space.subspace(self.measurement_vectors.T)
        """The outer product of the measurement vectors."""
        if self.measurement_blade.is_zero():
            raise ValueError("the measurements depend on each other, so their outer product is zero")

    @property
    def data_vector(self) -> np.ndarray:
        """The vector y of the measurement blade whose inner products with the measurement vectors are the innovations. It has
        the most probable values of all random numbers, and ``|y|²`` is the normalised innovation squared."""
        q = self.measurement_blade.basis_matrix
        return q @ np.linalg.solve(self.measurement_vectors @ q, self.innovation)

    @property
    def estimate(self) -> np.ndarray:
        """The updated mean."""
        return self.mean + self.state_vectors @ self.data_vector

    @property
    def error_vectors(self) -> np.ndarray:
        """The rejections of the state vectors from the measurement blade, as rows."""
        return np.stack([self.measurement_blade.reject_vector(v) for v in self.state_vectors])

    @property
    def covariance(self) -> Covariance:
        """The updated covariance, the inner products of the error vectors."""
        return Covariance(self.error_vectors)

    @property
    def log_likelihood(self) -> float:
        y = self.data_vector
        return -0.5 * (float(y @ y) + self.innovation.size * math.log(2.0 * math.pi)) \
            - math.log(abs(self.measurement_blade.weight))


__all__ = ["UpdateGeometry"]
