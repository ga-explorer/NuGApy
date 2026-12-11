"""Error statistics and reporting (port of GAFL ``DataStatistics`` and the evaluators' ``PrintResults``)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


class DataStatistics:
    """Accumulates scalar errors and reports min / median / max / modified z-score outlier ratio."""

    def __init__(self, capacity: int = 0) -> None:
        self._values: list[float] = []

    def add(self, value: float) -> None:
        self._values.append(float(value))

    def __len__(self) -> int:
        return len(self._values)

    @property
    def values(self) -> np.ndarray:
        return np.asarray(self._values, dtype=np.float64)

    def get_min(self) -> float:
        return float(np.min(self.values)) if self._values else float("nan")

    def get_max(self) -> float:
        return float(np.max(self.values)) if self._values else float("nan")

    def get_median(self) -> float:
        return float(np.median(self.values)) if self._values else float("nan")

    def get_modified_z_score_outlier_ratio(self, threshold: float = 3.5) -> float:
        """Fraction of samples with |0.6745·(x − median)/MAD| > threshold (0 when MAD = 0)."""
        if not self._values:
            return 0.0
        v = self.values
        med = np.median(v)
        mad = np.median(np.abs(v - med))
        if mad == 0.0:
            return 0.0
        z = 0.6745 * (v - med) / mad
        return float(np.mean(np.abs(z) > threshold))


@dataclass
class BenchmarkResult:
    dimensions: int
    name: str
    statistics: DataStatistics
    display_tolerance: float
    note: str = ""
    tags: tuple[str, ...] = field(default_factory=tuple)

    @property
    def max_error(self) -> float:
        return self.statistics.get_max()

    @property
    def passed(self) -> bool:
        # Worst-trial error at or below the gate: intrinsic double-precision noise, accepted
        # silently. The comparison is NaN-safe in the right direction: a non-finite maximum
        # fails every `<=` comparison and is always reported.
        m = self.max_error
        return bool(m <= self.display_tolerance)

    def format(self) -> str:
        s = self.statistics
        return (
            f"\n{f'[{self.note}] ' if self.note else ''}Dimension: {self.dimensions}, [{self.name}]\n"
            f"{'Minimum Error':<15}: {s.get_min():12.5E}\n"
            f"{' Median Error':<15}: {s.get_median():12.5E}\n"
            f"{'Maximum Error':<15}: {s.get_max():12.5E}\n"
            f"{'Modified Z-Score Outlier Ratio':<15}: {s.get_modified_z_score_outlier_ratio():12.5E}\n"
        )
