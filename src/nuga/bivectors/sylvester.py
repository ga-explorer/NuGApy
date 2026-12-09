"""Port of ``SylvesterBivector``: blades come from the base canonical bivector ``T·C·Tᵀ``
(``T = diag(√s)·Qᵀ``), mapped back with ``T⁻¹``."""

from __future__ import annotations

from .quadratic import QuadraticBivector


class SylvesterBivector(QuadraticBivector):
    def _invalidate_caches(self) -> None:
        super()._invalidate_caches()
        self._blades = None

    def _to_base_bivector(self):
        sp = self._space
        return sp.base_metric_space.bivector_from_coefficients_matrix(sp.map_bivector_to_base_space(self._c))

    def _compute_blades(self) -> list:
        sp = self._space
        blades = []
        for base_blade in self._to_base_bivector().decompose_to_blades():
            basis = sp.map_column_vectors_from_base_space(base_blade.basis_matrix)
            blades.append(sp.subspace(basis, base_blade.weight, False))
        return blades

    def decompose_to_blades(self) -> list:
        if getattr(self, "_blades", None) is None:
            self._blades = self._compute_blades()
        return list(self._blades)

    def get_invariant_subspaces(self) -> list:
        return self.decompose_to_blades()

    def get_commuting_subspaces(self) -> list:
        return self.decompose_to_blades()


__all__ = ["SylvesterBivector"]
