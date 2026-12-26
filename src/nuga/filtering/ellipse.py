"""The ellipse of an uncertain phasor."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import norm

from .covariance import Covariance


class UncertainEllipse:
    """The ellipse that ``Re(z e^{iθ})`` runs through for growing θ, with the errors of its shape and position.

    ``phasor`` is z in ℂⁿ, and ``covariance`` belongs to the 2n numbers (Re z, Im z). The ellipse is
    ``a cos(θ + φ) u + b sin(θ + φ) v`` with the semi-axes a ≥ b and orthonormal vectors u and v, so the point turns from u to v.

    The deviations are of first order in the errors. Some values are not defined for a circle or a line:

    - For a circle, the direction u in the plane and the phase φ are arbitrary. :attr:`has_axes` is false if the semi-axes differ by
      less than ``limit`` standard deviations.
    - For a line, the plane and the sense of the rotation are arbitrary. :attr:`has_plane` is false if b is less than ``limit``
      standard deviations.

    The deviations of such values are infinite.
    """

    def __init__(self, phasor, covariance, limit: float = 3.0) -> None:
        z = np.array(phasor, dtype=np.complex128).reshape(-1)
        n = z.size
        if n < 2:
            raise ValueError("an ellipse needs at least two dimensions")
        self.phasor, self.covariance, self.limit = z, Covariance.of(covariance, 2 * n), float(limit)
        if not np.any(z):
            raise ValueError("the phasor is zero")
        square = np.sum(z * z)
        self.phase = 0.5 * float(np.angle(square)) if abs(square) > 1e-14 * np.sum(np.abs(z) ** 2) else 0.0
        w = z * np.exp(-1j * self.phase)
        if np.max(w.real) < -np.min(w.real):
            self.phase += math.pi if self.phase <= 0.0 else -math.pi
            w = -w
        self.semi_major, b = float(np.linalg.norm(w.real)), float(np.linalg.norm(w.imag))
        self.major_axis = w.real / self.semi_major
        if b > 1e-14 * self.semi_major:
            v = -w.imag / b
        else:
            # Any direction will do for a line.
            v = np.eye(n)[int(np.argmin(np.abs(self.major_axis)))]
            b = 0.0
        v = v - (self.major_axis @ v) * self.major_axis
        self.semi_minor, self.minor_axis = b, v / np.linalg.norm(v)
        a, u, v = self.semi_major, self.major_axis, self.minor_axis
        rest = np.cross(u, v)[None] if n == 3 else np.linalg.svd(np.stack([u, v]))[2][2:]
        # The parts of dw = e^{-iφ} dz along u, v and the normal directions, as functions of (Re dz, Im dz).
        c, s = math.cos(self.phase), math.sin(self.phase)

        def real(x):
            return np.concatenate([c * x, s * x], axis=-1)

        def imaginary(x):
            return np.concatenate([-s * x, c * x], axis=-1)

        self._sizes = np.stack([real(u), -imaginary(v)])
        self.axes_covariance = self.covariance.map(self._sizes)
        """The covariance of (a, b)."""
        self.has_axes = a - b > limit * self._deviation(self._sizes[0] - self._sizes[1])
        self.has_plane = b > limit * self._deviation(self._sizes[1])
        across, along = real(v), imaginary(u)
        self._turn = (a * across - b * along) / (a * a - b * b) if self.has_axes else None
        self._phase = (a * along - b * across) / (a * a - b * b) if self.has_axes else None
        self._tilts = real(rest) / a, -imaginary(rest) / b if self.has_plane else None

    def _deviation(self, row: np.ndarray) -> float:
        return float(self.covariance.map(row[None]).deviations[0])

    @property
    def semi_axis_deviations(self) -> np.ndarray:
        """The standard deviations of a and b."""
        return self.axes_covariance.deviations

    @property
    def phase_deviation(self) -> float:
        """The standard deviation of φ in radians."""
        return self._deviation(self._phase) if self.has_axes else math.inf

    @property
    def direction_deviation(self) -> float:
        """The standard deviation of the angle of u in the plane, in radians."""
        return self._deviation(self._turn) if self.has_axes else math.inf

    @property
    def tilt_deviations(self) -> np.ndarray:
        """The largest standard deviations of the angles by which u and v leave the plane, in radians. For n = 2 they are zero."""
        if len(self.phasor) == 2:
            return np.zeros(2)
        roots = [None if t is None else self.covariance.map(t).root for t in self._tilts]
        return np.array([math.inf if r is None else np.linalg.norm(r, 2) if r.size else 0.0 for r in roots])

    @property
    def normal(self) -> np.ndarray:
        """For n = 3, the unit vector around which the point turns counterclockwise."""
        if len(self.phasor) != 3:
            raise ValueError("a plane has one normal vector only in three dimensions")
        return np.cross(self.major_axis, self.minor_axis)

    @property
    def normal_covariance(self) -> Covariance:
        """The covariance of the normal vector, if the plane is defined."""
        if len(self.phasor) != 3 or not self.has_plane:
            raise ValueError("the normal vector is not defined")
        return self.covariance.map(-np.outer(self.major_axis, self._tilts[0]) - np.outer(self.minor_axis, self._tilts[1]))

    @property
    def sense(self) -> int:
        """For n = 2, +1 if the point turns counterclockwise and −1 if it turns clockwise."""
        if len(self.phasor) != 2:
            raise ValueError("the sense of a rotation has a sign only in two dimensions. See normal and minor_axis.")
        u, v = self.major_axis, self.minor_axis
        return 1 if u[0] * v[1] - u[1] * v[0] > 0.0 else -1

    @property
    def sense_probability(self) -> float:
        """For n = 2, the probability that :attr:`sense` is right."""
        d = float(self.semi_axis_deviations[1])
        return 1.0 if d == 0.0 and self.semi_minor > 0.0 else 0.5 if d == 0.0 else float(norm.cdf(self.semi_minor / d))

    def __repr__(self) -> str:
        a, b = self.semi_axis_deviations
        return f"UncertainEllipse(a={self.semi_major:.6g}±{a:.2g}, b={self.semi_minor:.6g}±{b:.2g})"


__all__ = ["UncertainEllipse"]
