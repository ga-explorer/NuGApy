"""The shared values of equations, means, observers, flows and covariances of maps, and of bilinear forms."""

import math

import numpy as np

from nuga.estimation import fit_outermorphism
from nuga.filtering import Covariance, ExtendedPoseStates, InertialFilter
from nuga.forms import BilinearForm
from nuga.outermorphisms import OuterDerivation, Outermorphism
from nuga.spaces.canonical import CanonicalQuadraticSpace
from nuga.spaces.euclidean import EuclideanQuadraticSpace
from nuga.spaces.sylvester import SylvesterQuadraticSpace

from .test_outermorphism_reference_values import projector
from .test_reference_values import check, load


def test_map_operations():
    inputs, outputs = load("outermorphism-operations")
    inner, outer = (SylvesterQuadraticSpace.sylvester(inputs[k]) for k in ("metric_in", "metric_out"))
    space = CanonicalQuadraticSpace.from_signature(3, 1, 0)
    f, g = Outermorphism.from_matrix(inner, inputs["a"], outer), Outermorphism.from_matrix(space, inputs["square"])
    x, z, w = (OuterDerivation.from_matrix(space, inputs[k]) for k in "pqc")
    weights, times = inputs["weights"][0], inputs["times"][0]

    def turn(d):
        return OuterDerivation.from_bivector(d.skew_bivector()).exp()

    def generator(t):
        return x + math.sin(3.0 * t) * z + t * t * w

    svd, moving = f.singular_value_decomposition(), turn(x).boost_and_rotation(inputs["observer"][0])
    check(outputs, {
        "solution": g.solve_many(inputs["y"][:4]),
        "least_squares": f.solve_least_squares(inputs["y"]),
        "smallest_gain": svd.smallest_gain(2),
        "condition": f.condition_number(2),
        "distance": f.distance_to_isometry(),
        "volume_preserving": g.volume_preserving_part().matrix,
        "conjugate": x.exp().conjugate_by(g).matrix,
        "order": Outermorphism.from_matrix(space, np.roll(np.eye(4), 1, 0).T).conjugate_by(g).get_order(),
        "mean": Outermorphism.mean([x.exp(), z.exp(), w.exp()], weights).matrix,
        "mean_similitude": Outermorphism.mean([turn(x), Outermorphism.scaling(space, 2.0) @ turn(z), turn(w)], weights).matrix,
        "boost": moving.boost.matrix,
        "rotation": moving.rotation.matrix,
        "rapidity": moving.rapidity,
        "velocity": moving.velocity,
        "boost_bivector": moving.bivector.coefficients_matrix,
        "magnus": OuterDerivation.magnus_exp(generator, 0.2, 1.5, 3).matrix,
        "magnus_samples": OuterDerivation.magnus_exp_of_samples(times, [generator(t) for t in times]).matrix,
    })


def test_coning():
    inputs, outputs = load("filter-coning")
    s = ExtendedPoseStates()
    r, t = s.decode(s.exp(inputs["change"][0]))
    f = InertialFilter.create(r, t[:, 0], t[:, 1], np.repeat([0.01, 0.04, 0.09], 3), np.full(6, 0.01), 1e-3, coning_correction=True)
    for k, (w, a) in enumerate(zip(inputs["w"], inputs["a"])):
        f.predict_inertial(w, a, 0.2 if k == 1 else 0.1, 1e-3)
    check(outputs, {"rotation": f.rotation, "velocity": f.velocity, "position": f.position, "covariance": f.covariance.matrix})


def test_the_covariance_of_the_image_of_a_plane():
    inputs, outputs = load("outermorphism-covariance")
    x, y = (SylvesterQuadraticSpace.sylvester(inputs[k]) for k in ("metric_in", "metric_out"))
    fit, blade = fit_outermorphism(x, inputs["source"], inputs["target"], y), x.subspace(inputs["plane"])
    others = [y.subspace(inputs["others"][:, 2 * k:2 * k + 2]) for k in range(3)]
    exact, uncertain = fit.subspace_covariance(blade), fit.subspace_covariance(blade, Covariance.of(1e-4, 4))
    check(outputs, {"image": projector(exact.mean), "exact": [exact.distance(b) for b in others],
                    "uncertain": [uncertain.distance(b) for b in others]}, 1e-8)


def test_bilinear_forms():
    inputs, outputs = load("bilinear-form")
    space = SylvesterQuadraticSpace.sylvester(inputs["metric"])
    form, stiffness, mass = (BilinearForm.from_matrix(space, inputs[k]) for k in ("matrix", "stiffness", "mass"))
    symmetric, a, u = form.symmetric_part(), inputs["a"], space.subspace(inputs["u"])
    axes, modes = symmetric.principal_axes(), stiffness.principal_axes(mass)
    degenerate = BilinearForm.from_matrix(space, a @ np.diag([1.0, -2.0, 0.0]) @ a.T)
    check(outputs, {
        "value": form(inputs["x"][0], inputs["y"][0]),
        "quadratic": form.quadratic(inputs["x"][0]),
        "many": form.evaluate_many(inputs["u"], inputs["v"]),
        "blades": form.evaluate_blades(u, space.subspace(inputs["v"], 2.0)),
        "compound": form.compound_matrix(2),
        "pull_back": form.pull_back(Outermorphism.from_matrix(EuclideanQuadraticSpace.euclidean(3), a, space)).matrix,
        "operator": form.to_operator().matrix,
        "bivector": form.to_bivector().coefficients_matrix,
        "from_bivector": BilinearForm.from_bivector(space.bivector_from_coefficients_matrix(inputs["c"])).matrix,
        "signatures": [*symmetric.signature, *degenerate.signature, degenerate.rank],
        "radical": projector(degenerate.radical()),
        "complement": projector(form.orthogonal_complement(u)),
        "principal_values": axes.values,
        "principal_plane": projector(axes.subspace(1, 2)),
        "modes": modes.values,
        "softest_mode": projector(modes.subspace(0)),
        "nearest_positive": form.nearest_positive().matrix,
        "limited": form.nearest_positive(0.3, mass).matrix,
    })
