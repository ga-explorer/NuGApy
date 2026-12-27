"""Estimation: fits of transformations and linear maps to measured objects."""

from .fitted_objects import FlatFit, RoundFit, SubspaceFit, fit_flat, fit_round, principal_subspace
from .least_squares import LeastSquaresResult, least_squares
from .linear_maps import MapFitResult, ProjectiveMapFit, fit_outermorphism
from .transformations import TransformationFit, TransformationFitResult, TransformationGroup

__all__ = ["FlatFit", "LeastSquaresResult", "MapFitResult", "ProjectiveMapFit", "RoundFit", "SubspaceFit", "TransformationFit", "TransformationFitResult", "TransformationGroup", "fit_flat", "fit_outermorphism", "fit_round", "least_squares", "principal_subspace"]
