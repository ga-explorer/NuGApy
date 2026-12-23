"""Named bases: labels for LaTeX and text output, and the change between the metric basis and the display basis.

The conformal display basis is (e_o, e₁, …, e_n, e_∞), with e_o = ½(e₋ − e₊) and e_∞ = e₋ + e₊ in terms of the basis
(e₁, …, e_n, e₊, e₋) that stores the metric, as in :mod:`nuga.geometry`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from .canonical import CanonicalQuadraticSpace
from .euclidean import EuclideanQuadraticSpace


def cga_basis_matrices(n: int) -> tuple[np.ndarray, np.ndarray]:
    """(forward, inverse) coordinate maps between (e₁…e_n, e₊, e₋) and (e_o, e₁…e_n, e_∞)."""
    forward, inverse = np.zeros((n + 2, n + 2)), np.zeros((n + 2, n + 2))
    k = np.arange(n)
    forward[k + 1, k] = inverse[k, k + 1] = 1.0
    forward[[0, -1], n] = -1.0, 0.5
    forward[[0, -1], n + 1] = 1.0, 0.5
    inverse[[n, n + 1], 0] = -0.5, 0.5
    inverse[[n, n + 1], -1] = 1.0, 1.0
    return forward, inverse


@dataclass(frozen=True, eq=False)
class QuadraticSpaceBasisSpecs:
    """A canonical space with the names of its display basis."""

    space: CanonicalQuadraticSpace
    euclidean_space: EuclideanQuadraticSpace
    latex_labels: tuple[str, ...]
    text_labels: tuple[str, ...]
    basis_map: np.ndarray = field(repr=False)
    basis_map_inverse: np.ndarray = field(repr=False)

    @staticmethod
    @lru_cache
    def vga(n: int) -> "QuadraticSpaceBasisSpecs":
        """Euclidean space of n ≥ 2 dimensions, labels 1…n."""
        if n < 2:
            raise ValueError("At least two dimensions are required.")
        labels = tuple(str(i + 1) for i in range(n))
        return QuadraticSpaceBasisSpecs(CanonicalQuadraticSpace.euclidean(n), EuclideanQuadraticSpace.euclidean(n),
                                        labels, labels, np.eye(n), np.eye(n))

    @staticmethod
    @lru_cache
    def cga(n: int, orthogonal: bool = False) -> "QuadraticSpaceBasisSpecs":
        """Conformal space of n ≥ 4 dimensions (n − 2 Euclidean ones), shown in the null basis (e_o, …, e_∞), or with
        ``orthogonal`` in the basis (…, e₊, e₋)."""
        if n < 4:
            raise ValueError("At least four dimensions are required.")
        labels = tuple(str(i + 1) for i in range(n - 2))
        if orthogonal:
            latex = text = (*labels, "+", "-")
            maps = np.eye(n), np.eye(n)
        else:
            latex, text = ("o", *labels, r"\infty"), ("o", *labels, "∞")
            maps = cga_basis_matrices(n - 2)
        return QuadraticSpaceBasisSpecs(CanonicalQuadraticSpace.minkowski(n), EuclideanQuadraticSpace.euclidean(n - 2),
                                        latex, text, *maps)

    @property
    def dimension(self) -> int:
        """The dimension n of the space."""
        return self.space.dimensions

    def display_terms(self, x, tolerance: float = 0.0) -> dict[tuple[int, ...], float]:
        """Coefficients in the display basis, by blade (index tuple), ordered by grade.

        ``x`` is a number, a subspace of ``space`` or a multivector whose algebra has the same metric. Coefficients
        up to ``tolerance`` times the largest one are dropped.
        """
        from ..algebra import GeometricAlgebra, Multivector, from_subspace

        plain = GeometricAlgebra.euclidean()
        if isinstance(x, Multivector):
            terms = x.terms
        elif np.isscalar(x):
            terms = {0: float(x)} if x else {}
        else:
            terms = from_subspace(x).terms
        if not np.array_equal(self.basis_map, np.eye(self.dimension)):
            columns = plain.vectors(self.basis_map)
            total = plain.zero()
            for blade, value in terms.items():
                factors = [columns[i] for i in range(self.dimension) if blade >> i & 1]
                total = total + (plain.outer_product(factors) if factors else plain.scalar(1.0)) * value
            terms = total.terms
        limit = tolerance * max(map(abs, terms.values()), default=0.0)
        named = {tuple(i for i in range(self.dimension) if b >> i & 1): v for b, v in terms.items() if abs(v) > limit}
        return dict(sorted(named.items(), key=lambda item: (len(item[0]), item[0])))

    def to_latex(self, x, tolerance: float = 0.0) -> str:
        """LaTeX text in the display basis; see :meth:`display_terms` for the arguments."""
        return self._format(x, tolerance, lambda idx: r"\boldsymbol{e}_{%s}" % ",".join(self.latex_labels[i] for i in idx),
                            lambda mantissa, exponent: r"%s\times10^{%d}" % (mantissa, exponent), "")

    def to_text(self, x, tolerance: float = 0.0) -> str:
        """Plain text in the display basis; see :meth:`display_terms` for the arguments."""
        return self._format(x, tolerance, lambda idx: "<%s>" % ", ".join(self.text_labels[i] for i in idx),
                            lambda mantissa, exponent: f"{mantissa} * 10^{exponent}", "<>")

    def _format(self, x, tolerance, blade, power, scalar_suffix) -> str:
        parts = []
        for idx, value in self.display_terms(x, tolerance).items():
            sign = "-" if value < 0 else "+"
            number = f"{abs(value):.8G}"
            if "E" in number:
                mantissa, exponent = number.split("E")
                number = power(mantissa, int(exponent))
            if not idx:
                body = number + scalar_suffix
            else:
                body = blade(idx) if abs(value) == 1 else f"{number} {blade(idx)}"
            parts.append(f"{sign} {body}")
        text = " ".join(parts) or "0"
        return text[2:] if text.startswith("+ ") else text.replace("- ", "-", 1) if text.startswith("- ") else text
