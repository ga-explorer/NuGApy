"""Port of ``WittBivector``: blades come from the canonical bivector ``Hᵀ·C·H`` of the Hadamard
canonical space, mapped back with ``H``."""

from __future__ import annotations

from .quadratic import QuadraticBivector


class WittBivector(QuadraticBivector):
    def _invalidate_caches(self) -> None:
        super()._invalidate_caches()
        self._blades = None

    def _to_canonical_bivector(self):
        sp = self._space
        return sp.canonical_space.bivector_from_coefficients_matrix(sp.map_matrix_to_canonical(self._c))

    def _compute_blades(self) -> list:
        sp = self._space
        blades = []
        for canonical_blade in self._to_canonical_bivector().decompose_to_blades():
            basis = sp.map_column_vectors_from_canonical(canonical_blade.basis_matrix)
            blades.append(sp.subspace(basis, canonical_blade.weight, False))
        return blades

    def decompose_to_blades(self) -> list:
        if getattr(self, "_blades", None) is None:
            self._blades = self._compute_blades()
        return list(self._blades)

    def get_invariant_subspaces(self) -> list:
        return self.decompose_to_blades()

    def get_commuting_subspaces(self) -> list:
        return self.decompose_to_blades()


__all__ = ["WittBivector"]
