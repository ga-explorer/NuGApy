"""Python ports of the C# accuracy evaluators in ``QuadraticSpaces/Validations``.

Each evaluator runs the same benchmarks as its C# counterpart (same reference formulas, same
error definitions, same contracts) and collects one :class:`DataStatistics` per reported line.
The random streams differ from ``System.Random``, so individual numbers differ from the C#
output; the pass criterion is the same: a benchmark passes when its maximum error is below the
display tolerance (the C# ``PrintResults`` prints nothing in that case).
"""

from .statistics import BenchmarkResult, DataStatistics
from .random import CsRandom
from .reference_metric import ReferenceMetricContext

__all__ = ["BenchmarkResult", "DataStatistics", "CsRandom", "ReferenceMetricContext"]
