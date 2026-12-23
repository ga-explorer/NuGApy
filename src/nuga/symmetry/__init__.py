"""Symmetry-indexed operators for vector-valued signals (port of the C# ``SymmetryOperators`` library).

Choose a symmetry group G. The operator class is everything real-linear that commutes with G; the transform is the
decomposition of the space into irreducible pieces of G; the transfer object is the operator on each piece; the
distance of an operator from the class is measured by group averaging.

====================  =============================================================================================
``groups``            finite groups, U(1), SO(N), tori, products; channel and time symmetries
``commutant``         commutants, Theorem 1 and :class:`OperatorClass`
``dihedral``          phase shift plus phase-order reversal, matrix-valued transfer blocks
``dual_polarization`` SU(2) on Jones vectors, quaternion-valued transfer objects
``transforms``        sequence, Clarke, joint and analytic transforms; the DFT as a rotor
``operators``         projections and distances, circulants, convolutions, Hilbert, rotating-frame, coupled circuits
``polarization``      the split of a Fourier coefficient into two circles; polarized harmonic spectrum
``time_frequency``    STFT and analytic signal per channel, instantaneous polarization
``steered``           steered (rotor) convolutions
``passivity``         passivity certificates and unbalance margins
``ladder``            the ladder of classes and :class:`SymmetrySignalModel`
====================  =============================================================================================

Theorem numbers refer to the paper *Symmetry-Indexed Operator Theory for Vector-Valued Signals* (v5). Signals have shape
(T, N), time first, as in :mod:`nuga.signals`; phasor vectors z ∈ ℂⁿ are embedded as (Re z, Im z) ∈ ℝ²ⁿ.
"""

from . import (commutant, dihedral, dual_polarization, groups, ladder, operators, passivity, polarization, steered,
               time_frequency, transforms)
from .commutant import (IrreducibleType, IsotypicComponent, OperatorClass, basis_commuting_with, classify_irreducible,
                        commutant_basis, commutant_dimension, project_onto_basis, schur_prediction)
from .groups import (CircleGroup, FiniteMatrixGroup, ProductGroup, RotationGroup, SymmetryGroup, TorusGroup,
                     channel_and_time)
from .ladder import LADDER_TABLE, PhasorRung, SymmetrySignalModel, circuit_rungs, classify, cyclic_rungs, dihedral_rungs
from .operators import (CirculantOperator, ConvolutionOperator, RotatingFrameOperator, hilbert, nested_residual, project,
                        rho, rho_j)
from .passivity import BalancedStability, MemorylessPassivity, certify_passivity, is_passive
from .polarization import PlaneMode, PolarizedHarmonicSpectrum, polarization_in_plane
from .steered import SteeredConvolution
from .time_frequency import ChannelUniformAnalysis, analytic_signal
from .transforms import (ClarkeTransform, DftCartanStructure, RealifiedDftRotor, SequenceTransform,
                         SparseSequenceRealization, analytic_map, inverse_joint_dft, joint_dft)
from ._kernels import realify

__all__ = [n for n in dir() if not n.startswith("_")]
