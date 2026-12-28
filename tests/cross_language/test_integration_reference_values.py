"""The shared values of derivatives of derivatives, integrals, and differential forms."""

import math

import numpy as np

from nuga import calculus as gc
from nuga.algebra import GeometricAlgebra
from nuga.calculus import cos, sin
from nuga.calculus.integration import IntegrationDomain
from nuga.forms import DifferentialForm
from nuga.spaces.euclidean import EuclideanQuadraticSpace

from .test_reference_values import check, load


def dense(ga, x):
    """The coefficients of a multivector in the order of the bit masks of the basis blades."""
    n = ga.dimension
    return [x[tuple(i for i in range(n) if mask >> i & 1)] for mask in range(1 << n)]


def test_integration_and_forms():
    inputs, outputs = load("integration-and-forms")
    ga, space = GeometricAlgebra.from_diagonal([-1.0, 1.0, 1.0]), GeometricAlgebra.euclidean(3)
    c = ga.zero()
    for mask, value in enumerate(inputs["c"][0]):
        blade = ga.scalar(value)
        for i in range(3):
            if mask >> i & 1:
                blade = blade ^ ga.vector_term(i)
        c = c + blade
    x, y, apex = ga.vector(*inputs["x"][0]), inputs["y"][0], ga.vector(*inputs["corner"][0])
    columns = ga.vectors(inputs["frame"])

    def field(p):
        return p * c * p + c * sin(p[0])

    def bend(*u):
        return sum((columns[i] * (t + 0.3 * sin(t * u[(i + 1) % len(u)])) for i, t in enumerate(u)), apex)

    def patch(m, simplex=False):
        return IntegrationDomain.from_parametrization(bend, [(0, 1)] * m, simplex=simplex)

    results = {
        "curl_curl": dense(ga, gc.curl(lambda p: gc.curl(field, p), x)),
        "square": dense(ga, gc.vector_derivative(lambda p: gc.vector_derivative(field, p), x)),
        "divergence_gradient": gc.divergence(lambda p: gc.gradient(lambda q: (q * q).scalar_part * cos(q[1]), p), x).scalar_part,
    }
    plane = GeometricAlgebra.from_diagonal([-1.0, 1.0])
    for k in range(4):
        w = DifferentialForm(ga, k, lambda p, k=k: field(p).grade(k))
        results[f"hodge_{k}"] = dense(ga, w.hodge_dual()(x).components)
        results[f"laplacian_{k}"] = dense(ga, w.laplacian()(x).components)
        pulled = 0.0
        if k < 3:
            pulled = dense(plane, w.pullback(lambda q: bend(q[0], q[1]), plane)(plane.vector(*y)).components) + [0.0] * 4
        results[f"pull_back_{k}"] = pulled
        if k > 0:
            results[f"codifferential_{k}"] = dense(ga, w.codifferential()(x).components)
            results[f"integral_{k}"] = w.integrate(patch(k), order=6)
            results[f"simplex_{k}"] = w.integrate(patch(k, True), order=6)
            results[f"flat_{k}"] = w.integrate(IntegrationDomain.simplex([apex, *columns[:k]]), order=6)
        if k < 3:
            d = w.exterior_derivative()
            results[f"derivative_{k}"] = dense(ga, d(x).components)
            results[f"boundary_{k}"] = w.integrate(patch(k + 1).boundary(), order=6)
            results[f"potential_{k}"] = dense(ga, d.potential(apex, order=8)(x).components)

    faces = [[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 4, 2], [2, 4, 3], [3, 4, 1]]
    mesh, direction = IntegrationDomain.mesh(space, inputs["points"], faces), inputs["density"][0]
    solid, shell = mesh.cone(space.vector(*inputs["x"][0])).moments(signed=True), mesh.moments()
    weighted = mesh.moments(lambda p: 1.0 + float(np.dot(p.to_vector(3), direction)) ** 2, order=4)
    results |= {
        "shell_mass": shell.mass, "shell_centroid": dense(space, shell.centroid), "shell_second": shell.second_moment,
        "solid_mass": solid.mass, "solid_centroid": dense(space, solid.centroid),
        "solid_inertia": solid.inertia(EuclideanQuadraticSpace.euclidean(3), space.vector(*direction)).matrix,
        "weighted_mass": weighted.mass, "weighted_second": weighted.second_moment,
        "measure": patch(2).measure(order=6), "directed_measure": dense(ga, patch(2).directed_measure(order=6)),
        "adaptive": patch(1).integrate_adaptive(lambda p: math.sqrt(abs(p[0] - inputs["corner"][0, 0]))).value,
    }
    check(outputs, results)
