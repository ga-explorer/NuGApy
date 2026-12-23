"""Named bases and their LaTeX and text output."""

import numpy as np
import pytest

from nuga.algebra import GeometricAlgebra
from nuga.geometry.canonical_cga import CanonicalCGaGeometricSpace
from nuga.spaces.basis_specs import QuadraticSpaceBasisSpecs as Specs, cga_basis_matrices


def test_vga_output():
    s = Specs.vga(3)
    ga = GeometricAlgebra.euclidean(3)
    x = ga.scalar(2) - ga.vector_term(0, 1) + ga.blade_term((0, 1), 1.5e-12)
    assert s.to_text(x) == "2<> -<1> + 1.5 * 10^-12 <1, 2>".replace(" -<", " - <")
    assert s.to_latex(x) == r"2 - \boldsymbol{e}_{1} + 1.5\times10^{-12} \boldsymbol{e}_{1,2}"
    assert s.to_text(-x).startswith("-2<> + <1>")
    assert s.to_text(x, tolerance=1e-10) == "2<> - <1>"
    assert s.to_text(ga.zero()) == "0" and s.to_text(0.0) == "0"


def test_subspaces_are_shown():
    s = Specs.vga(3)
    blade = s.space.subspace(np.array([[1.0, 0, 0], [0, 0, 2.0]]).T)
    assert s.to_text(blade) in ("<1, 3>", "2 <1, 3>")


def test_conformal_basis():
    forward, inverse = cga_basis_matrices(3)
    np.testing.assert_allclose(forward @ inverse, np.eye(5))
    metric = np.diag([1.0, 1, 1, 1, -1])
    gram = inverse.T @ metric @ inverse
    assert gram[0, 0] == gram[-1, -1] == 0 and gram[0, -1] == -1
    s = Specs.cga(5)
    ga = GeometricAlgebra.from_diagonal(np.diag(metric))
    e_inf, e_o = ga.vector(*inverse[:, -1]), ga.vector(*inverse[:, 0])
    assert s.to_text(e_inf) == "<∞>" and s.to_text(e_o) == "<o>"
    assert s.to_latex(e_o ^ e_inf) == r"\boldsymbol{e}_{o,\infty}"
    assert s.display_terms(ga.scalar(3)) == {(): 3.0}
    assert Specs.cga(5, orthogonal=True).to_text(ga.vector_term(4, 1)) == "<->"
    with pytest.raises(ValueError):
        Specs.cga(3)
    assert Specs.cga(5) is Specs.cga(5)


def test_conformal_basis_agrees_with_the_geometry_package():
    x = np.array([1.0, 2.0, 3.0])
    point = CanonicalCGaGeometricSpace.create(3).point(x)
    terms = Specs.cga(5).display_terms(point, 1e-12)
    # o + x + ½|x|² ∞
    assert terms == pytest.approx({(0,): 1.0, (1,): 1.0, (2,): 2.0, (3,): 3.0, (4,): 7.0})
