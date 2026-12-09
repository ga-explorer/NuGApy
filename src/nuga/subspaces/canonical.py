"""Port of ``CanonicalSubspace``: a blade of a :class:`CanonicalQuadraticSpace` (diagonal metric).

The metric algorithms are those of :class:`QuadraticSubspace`; this class adds the factories and the
conformal (CGA) helpers that read a Minkowski ``e₊ / e₋`` pair as ``e_o / e_∞``.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np

from ..kernels import utils as U
from .quadratic import QuadraticSubspace


class CanonicalSubspace(QuadraticSubspace):
    __slots__ = ()

    @classmethod
    def from_column_vectors(cls, space, basis, weight: float = 1.0, assume_orthonormal: bool = False) -> "CanonicalSubspace":
        return cls(space, basis, weight, assume_orthonormal)

    @classmethod
    def from_vectors(cls, space, vectors: Iterable, weight: float = 1.0, assume_orthonormal: bool = False) -> "CanonicalSubspace":
        return cls(space, np.column_stack([U.as_vector(v) for v in vectors]), weight, assume_orthonormal)

    # C# ``GetMetricCross{Matrix,Vector}Optimized``: the diagonal kernels already are the optimized path
    def get_metric_cross_matrix_optimized(self, other_matrix) -> np.ndarray:
        return self.get_metric_cross_matrix(other_matrix)

    def get_metric_cross_vector_optimized(self, vector) -> np.ndarray:
        return self.get_metric_cross_vector(vector)

    # --------------------------------------------------------------------- CGA helpers
    def _cga_indices(self) -> tuple[int, int]:
        n = self.space_dimensions
        return n - 2, n - 1

    def get_cga_vector_eo_scalar(self) -> float:
        if not self.is_vector():
            raise RuntimeError("Subspace is not a vector.")
        if self._space.is_euclidean:
            return 0.0
        ep, en = self._cga_indices()
        if self._space.is_minkowski:
            return self.weight * (self.basis_matrix[en, 0] - self.basis_matrix[ep, 0])
        raise RuntimeError("The space is not a Minkowski (conformal) space.")

    def get_cga_vector_ei_scalar(self) -> float:
        if not self.is_vector():
            raise RuntimeError("Subspace is not a vector.")
        if self._space.is_euclidean:
            return 0.0
        ep, en = self._cga_indices()
        if self._space.is_minkowski:
            return self.weight * (self.basis_matrix[en, 0] + self.basis_matrix[ep, 0]) / 2
        raise RuntimeError("The space is not a Minkowski (conformal) space.")

    def _epn_subscripts(self) -> list[str]:
        n = self.space_dimensions
        subs = [str(i + 1) for i in range(n)]
        subs[n - 2] = "p"
        subs[n - 1] = "n"
        return subs

    def to_cga_epn_text(self) -> str:
        return self.to_ga_text(self._epn_subscripts())

    def to_cga_epn_latex(self) -> str:
        return self.to_ga_latex(self._epn_subscripts())

    def _eoi_terms(self) -> list[tuple[tuple[int, ...], float]]:
        if not self._space.is_minkowski:
            raise RuntimeError("The space is not a Minkowski (conformal) space.")
        n = self.space_dimensions
        plus, minus = n - 2, n - 1
        z = self.tolerances.zero
        new: dict[tuple[int, ...], float] = {}

        def add(key, value):
            key = tuple(sorted(key))
            v = new.get(key, 0.0) + value
            if abs(v) <= z:
                new.pop(key, None)
            else:
                new[key] = v

        for key, coeff in self.get_ga_basis_scalar_dictionary().items():
            has_plus = plus in key
            has_minus = minus in key
            euclid = tuple(i for i in key if i not in (plus, minus))
            if not has_plus and not has_minus:
                add(euclid, coeff)
            elif has_plus and not has_minus:
                add(euclid + (plus,), -coeff)
                add(euclid + (minus,), 0.5 * coeff)
            elif not has_plus and has_minus:
                add(euclid + (plus,), coeff)
                add(euclid + (minus,), 0.5 * coeff)
            else:
                add(euclid + (plus, minus), -coeff)
        terms = [(k, v) for k, v in new.items() if abs(v) > z]
        terms.sort(key=lambda kv: (len(kv[0]), kv[0]))
        return terms

    def _format_number(self, value: float, latex: bool) -> str:
        import math

        if math.isnan(value):
            return r"\text{NaN}"
        if math.isinf(value):
            return r"\infty"
        eq = self.tolerances.equivalence
        if abs(value - round(value)) <= eq:
            return str(int(round(value)))
        if latex:
            for num, den in ((1, 2), (1, 4), (3, 4), (1, 3), (2, 3), (1, 6), (5, 6)):
                if abs(value - num / den) <= eq:
                    return rf"\frac{{{num}}}{{{den}}}"
            for den in range(2, 21):
                num = round(value * den)
                if abs(value - num / den) <= eq and abs(num) > self.tolerances.zero:
                    return rf"\frac{{1}}{{{den}}}" if abs(num - 1.0) <= eq else rf"\frac{{{float(num)}}}{{{den}}}"
        return f"{value:.6G}"

    def _eoi_string(self, latex: bool) -> str:
        terms = self._eoi_terms()
        if not terms:
            return "0"
        n = self.space_dimensions
        eq = self.tolerances.equivalence
        parts = []
        for t, (key, c) in enumerate(terms):
            a = abs(c)
            prefix = ("-" if c < 0 else "") if t == 0 else (" - " if c < 0 else " + ")
            if not key:
                parts.append(prefix + self._format_number(a, latex))
                continue
            coeff = "" if abs(a - 1.0) < eq else self._format_number(a, latex) + " "
            names = []
            for idx in key:
                if idx == n - 2:
                    names.append("o")
                elif idx == n - 1:
                    names.append(r"\infty" if latex else "∞")
                else:
                    names.append(str(idx + 1))
            blade = (r"\boldsymbol{e}_{" + ",".join(names) + "}") if latex else ("<" + ",".join(names) + ">")
            parts.append(prefix + coeff + blade)
        return "".join(parts) or "0"

    def to_cga_eoi_text(self) -> str:
        return self._eoi_string(False)

    def to_cga_eoi_latex(self) -> str:
        return self._eoi_string(True)


__all__ = ["CanonicalSubspace"]
