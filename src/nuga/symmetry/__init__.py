"""Symmetry-indexed operators for vector-valued signals (port of the C# ``SymmetryOperators`` library).

Choose a symmetry group G. The operator class is everything real-linear that commutes with G; the transform is the
decomposition of the space into irreducible pieces of G; the transfer object is the operator on each piece; the
distance of an operator from the class is measured by group averaging.

====================  =============================================================================================
``groups``            finite groups, U(1), SO(N), tori, products; channel and time symmetries
``commutant``         commutants, Theorem 1 and :class:`OperatorClass`
``modes``             the modes of any group, with type, multiplicity and matching bases
``dihedral``          phase shift plus phase-order reversal, matrix-valued transfer blocks
``dual_polarization`` SU(2) on Jones vectors, quaternion-valued transfer objects
``transforms``        sequence, Clarke, joint and analytic transforms; the DFT as a rotor
``operators``         projections and distances, circulants, convolutions, Hilbert, rotating-frame, coupled circuits
``polarization``      the split of a Fourier coefficient into two circles; polarized harmonic spectrum
``time_frequency``    STFT and analytic signal per channel, instantaneous polarization
``steered``           steered (rotor) convolutions
``passivity``         passivity certificates and unbalance margins
``causal``            passivity of state-space models, and the margin of loops that are not normal
``ladder``            the ladder of classes and :class:`SymmetrySignalModel`
====================  =============================================================================================

Theorem numbers refer to the paper *Symmetry-Indexed Operator Theory for Vector-Valued Signals* (v6). Signals have shape
(T, N), time first, as in :mod:`nuga.signals`; phasor vectors z ∈ ℂⁿ are embedded as (Re z, Im z) ∈ ℝ²ⁿ.
"""

from . import (causal, commutant, dihedral, dual_polarization, groups, ladder, modes, operators, passivity, polarization, steered,
               time_frequency, transforms)
from .causal import CausalPassivity, StabilityMargin, StateSpaceModel
from .commutant import (IrreducibleType, IsotypicComponent, OperatorClass, basis_commuting_with, classify_irreducible,
                        commutant_basis, commutant_dimension, project_onto_basis, schur_prediction)
from .groups import (CircleGroup, FiniteMatrixGroup, PermutationGroup, ProductGroup, RotationGroup, SymmetryGroup, TorusGroup,
                     channel_and_time, dual_three_phase, phase_permutations)
from .ladder import LADDER_TABLE, PhasorRung, SymmetrySignalModel, circuit_rungs, classify, cyclic_rungs, dihedral_rungs
from .modes import Mode, ModeDecomposition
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
