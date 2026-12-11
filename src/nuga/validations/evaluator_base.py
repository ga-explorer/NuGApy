"""Base class of the oracle accuracy evaluators (port of ``AccuracyEvaluatorBase.cs``).

A derived evaluator supplies the frames, contestants, input strata, the problem generator and transports, and the
catalog of operations; the base class runs the trials, scores every contestant against the oracle, and reports
per-operation statistics, paired win rates, defects and coverage.
"""

from __future__ import annotations

import csv
import inspect
import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Sequence

from .harness import (
    Contestant, DecisionValue, Operation, OperationKind, OracleFrame, OracleValue, Outcome, ResidualValue,
    TrialRecord, UndefinedValue,
)
from .random import CsRandom

EPS = 2.220446049250313e-16

_M64 = (1 << 64) - 1


def _splitmix(z: int) -> int:
    z = (z + 0x9E3779B97F4A7C15) & _M64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _M64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _M64
    return z ^ (z >> 31)


def mix_seed(*values: int) -> int:
    """Deterministic seed mixer (same bit operations as the C# ``MixSeed``)."""
    state = 0x9E3779B97F4A7C15
    for v in values:
        state ^= ((v & 0xFFFFFFFF) + 0x9E3779B97F4A7C15 + ((state << 6) & _M64) + (state >> 2)) & _M64
        state = _splitmix(state)
    return state & 0x7FFFFFFF


def _int32(x: int) -> int:
    x &= 0xFFFFFFFF
    return x - (1 << 32) if x >= (1 << 31) else x


def _string_hash(s: str) -> int:
    h = 17
    for ch in s:
        h = _int32(h * 31 + ord(ch))
    return h


def fmt(x: float) -> str:
    """C# ``Fmt``: "0.0e0" for |x| ≥ 1e4 or < 1e-2, otherwise "0.##"."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "-"
    if x == math.inf:
        return "inf"
    if x == 0.0:
        return "0"
    a = abs(x)
    if a >= 1e4 or a < 1e-2:
        mantissa, exponent = f"{x:.1e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    s = f"{x:.2f}".rstrip("0").rstrip(".")
    return s


def _snake(name: str) -> str:
    s = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name)
    s = re.sub(r"(?<=[A-Z])([A-Z][a-z])", r"_\1", s)
    s = re.sub(r"La_Te_X$", "LaTeX", s)                # B25: keep the TeX run together
    return s.lower()


class _FrameTrial:
    __slots__ = ("frame", "input", "algorithmic", "end_to_end", "perturbed")

    def __init__(self, frame, input, algorithmic, end_to_end, perturbed):
        self.frame = frame
        self.input = input
        self.algorithmic = algorithmic
        self.end_to_end = end_to_end
        self.perturbed = perturbed


class _FrameTruth:
    __slots__ = ("algorithmic", "end_to_end", "kappa", "floor", "failed", "failure_message")

    def __init__(self):
        self.algorithmic: Optional[OracleValue] = None
        self.end_to_end: Optional[OracleValue] = None
        self.kappa = 1.0
        self.floor = math.nan
        self.failed = False
        self.failure_message: Optional[str] = None


@dataclass
class _Summary:
    count: int = 0
    accurate: int = 0
    ambiguous: int = 0
    wrong: int = 0
    structural: int = 0
    missing_throw: int = 0
    unexpected_throw: int = 0
    correct_throw: int = 0
    oracle_failure: int = 0
    normalized_median: float = math.nan
    normalized_p95: float = math.nan
    normalized_max: float = math.nan
    algorithmic_median: float = math.nan
    end_to_end_median: float = math.nan
    floor_median: float = math.nan
    kappa_median: float = math.nan
    worst_trial: int = -1
    worst_detail: Optional[str] = None

    @property
    def failures(self) -> int:
        return self.wrong + self.structural + self.missing_throw + self.unexpected_throw


_FAILURES = (Outcome.WRONG_DECISION, Outcome.STRUCTURAL, Outcome.MISSING_THROW, Outcome.UNEXPECTED_THROW)


def _quantile(sorted_values: list[float], q: float) -> float:
    if not sorted_values:
        return math.nan
    # C# Math.Round rounds half to even, as does Python's round.
    return sorted_values[int(round(q * (len(sorted_values) - 1)))]


def _summarize(records: Iterable[TrialRecord]) -> _Summary:
    lst = list(records)
    s = _Summary(count=len(lst))
    for r in lst:
        o = r.outcome
        if o is Outcome.ACCURATE:
            s.accurate += 1
        elif o is Outcome.AMBIGUOUS:
            s.ambiguous += 1
        elif o is Outcome.WRONG_DECISION:
            s.wrong += 1
        elif o is Outcome.STRUCTURAL:
            s.structural += 1
        elif o is Outcome.MISSING_THROW:
            s.missing_throw += 1
        elif o is Outcome.UNEXPECTED_THROW:
            s.unexpected_throw += 1
        elif o is Outcome.CORRECT_THROW:
            s.correct_throw += 1
        elif o is Outcome.ORACLE_FAILURE:
            s.oracle_failure += 1

    accurate = [r for r in lst if r.outcome is Outcome.ACCURATE and math.isfinite(r.normalized)]
    if accurate:
        normalized = sorted(r.normalized for r in accurate)
        s.normalized_median = _quantile(normalized, 0.5)
        s.normalized_p95 = _quantile(normalized, 0.95)
        s.normalized_max = normalized[-1]
        s.algorithmic_median = _quantile(sorted(r.algorithmic for r in accurate), 0.5)
        s.kappa_median = _quantile(sorted(r.kappa for r in accurate), 0.5)
        e2e = sorted(r.end_to_end for r in accurate if math.isfinite(r.end_to_end))
        if e2e:
            s.end_to_end_median = _quantile(e2e, 0.5)
        floor = sorted(r.floor for r in accurate if math.isfinite(r.floor))
        if floor:
            s.floor_median = _quantile(floor, 0.5)

    for r in lst:
        if r.outcome in _FAILURES:
            s.worst_trial = r.trial
            s.worst_detail = f"{r.outcome.value}: {r.detail}"
            break
    if s.worst_trial < 0 and accurate:
        worst = max(accurate, key=lambda r: r.normalized)
        s.worst_trial = worst.trial
        s.worst_detail = f"normalised error {fmt(worst.normalized)}"
    return s


def _sign_test_p(a: int, b: int) -> float:
    n = a + b
    if n == 0:
        return 1.0
    k = min(a, b)
    log_term = -n * math.log(2.0)
    log_sum = log_term
    for i in range(k):
        log_term += math.log((n - i) / (i + 1))
        hi_ = max(log_sum, log_term)
        log_sum = hi_ + math.log(math.exp(log_sum - hi_) + math.exp(log_term - hi_))
    return min(1.0, 2.0 * math.exp(log_sum))


class AccuracyEvaluatorBase:
    """Runs the trials, scores every contestant against the oracle and prints the report."""

    EPS = EPS

    def __init__(self, title: str, configuration_name: str, dimensions: int, trials: int, seed: int):
        self.title = title
        self.configuration_name = configuration_name
        self.dimensions = dimensions
        self.trials = trials
        self.seed = seed
        self.perturbation_count = 2
        self.perturbation_size = math.ldexp(1.0, -60)
        self.ambiguity_factor = 1e3
        self.tie_relative = 0.25
        self.tie_absolute = 0.5
        self.significance = 0.01
        self.defect_threshold = 10.0
        self.print_strata = False
        self.csv_path: Optional[str] = None
        self.out: Callable[[str], None] = print
        self._records: dict[tuple[int, int], list[TrialRecord]] = {}
        self._generation_failures = 0

    # -- to be supplied by a derived evaluator -----------------------------------------------------------------------

    @property
    def contestants(self) -> Sequence[Contestant]:
        raise NotImplementedError

    @property
    def home_frames(self) -> Sequence[OracleFrame]:
        raise NotImplementedError

    @property
    def strata(self) -> Sequence[str]:
        raise NotImplementedError

    @property
    def catalog(self) -> Sequence[Operation]:
        raise NotImplementedError

    @property
    def covered_api_types(self) -> Sequence[type]:
        return []

    def generate(self, random: CsRandom, home: OracleFrame, stratum: int):
        raise NotImplementedError

    def to_problem(self, input, frame: OracleFrame):
        raise NotImplementedError

    def transport(self, problem, source: OracleFrame, target: OracleFrame):
        raise NotImplementedError

    def round(self, problem):
        raise NotImplementedError

    def perturb(self, problem, random: CsRandom, delta: float):
        raise NotImplementedError

    # -- trial layout ------------------------------------------------------------------------------------------------

    def trial_seed(self, trial: int) -> int:
        return mix_seed(self.seed, self.dimensions, len(self.configuration_name),
                        _string_hash(self.configuration_name), trial)

    def _trial_layout(self, trial: int):
        strata = self.strata
        frames = self.home_frames
        stratum = trial % len(strata)
        home = trial // len(strata) % len(frames)
        return stratum, home, frames[home]

    def _prepare_trial(self, trial: int) -> Optional[list[_FrameTrial]]:
        stratum, _, home_frame = self._trial_layout(trial)
        seed = self.trial_seed(trial)
        try:
            home_input = self.generate(CsRandom(seed), home_frame, stratum)
        except Exception:
            return None

        home_problem = self.to_problem(home_input, home_frame)
        frames: list[OracleFrame] = []
        for c in self.contestants:
            if not any(f is c.frame for f in frames):
                frames.append(c.frame)
        result = []
        for f, frame in enumerate(frames):
            end_to_end = self.transport(home_problem, home_frame, frame)
            inp = self.round(end_to_end)
            algorithmic = self.to_problem(inp, frame)
            perturbed = [self.perturb(algorithmic, CsRandom(mix_seed(seed, f, j)), self.perturbation_size)
                         for j in range(self.perturbation_count)]
            result.append(_FrameTrial(frame, inp, algorithmic, end_to_end, perturbed))
        return result

    def _compute_truth(self, operation: Operation, frame_trial: _FrameTrial) -> _FrameTruth:
        truth = _FrameTruth()
        try:
            truth.algorithmic = operation.oracle(frame_trial.algorithmic)
            if truth.algorithmic is None:
                return truth
            truth.end_to_end = operation.oracle(frame_trial.end_to_end)
            if operation.kind is not OperationKind.CONSISTENCY and not isinstance(truth.algorithmic, UndefinedValue):
                kappa = 0.0
                for perturbed in frame_trial.perturbed:
                    try:
                        p = operation.oracle(perturbed)
                    except Exception:
                        continue
                    if p is None or isinstance(p, UndefinedValue):
                        continue
                    d = truth.algorithmic.distance(p)
                    if math.isfinite(d):
                        kappa = max(kappa, d / self.perturbation_size)
                truth.kappa = max(kappa, truth.algorithmic.kappa if isinstance(truth.algorithmic, ResidualValue)
                                  else 1.0)
                if truth.end_to_end is not None and not isinstance(truth.end_to_end, UndefinedValue):
                    truth.floor = truth.end_to_end.distance(truth.algorithmic)
        except Exception as e:  # noqa: BLE001 - the oracle failure is reported
            truth.failed = True
            truth.failure_message = f"{type(e).__name__}: {e}"
        return truth

    def _score_contestant(self, operation: Operation, contestant: Contestant, frame_trial: _FrameTrial,
                          truth: _FrameTruth, trial: int, stratum: int, home: int):
        actual = None
        thrown: Optional[BaseException] = None

        def make(outcome, alg=math.nan, e2e=math.nan, normalized=math.nan, detail=None):
            return TrialRecord(trial, stratum, home, outcome, alg, e2e, truth.floor, truth.kappa, normalized, detail)

        if truth.failed:
            return make(Outcome.ORACLE_FAILURE, detail=truth.failure_message), None, None

        try:
            actual = operation.invoke(contestant, frame_trial.input)
        except Exception as e:  # noqa: BLE001 - a throw is scored
            thrown = e

        truth_value = truth.algorithmic
        domain_ambiguous = truth_value.domain_ambiguous or (
            isinstance(truth_value, UndefinedValue) and truth_value.ambiguous)

        if thrown is not None:
            if isinstance(truth_value, UndefinedValue):
                return make(Outcome.CORRECT_THROW), actual, thrown
            return (make(Outcome.AMBIGUOUS if domain_ambiguous else Outcome.UNEXPECTED_THROW,
                         detail=f"{type(thrown).__name__}: {thrown}"), actual, thrown)

        if isinstance(truth_value, UndefinedValue):
            return (make(Outcome.AMBIGUOUS if domain_ambiguous else Outcome.MISSING_THROW, detail=truth_value.reason),
                    actual, thrown)

        score = truth_value.compare(actual)

        if isinstance(truth_value, DecisionValue):
            if score.error == 0.0:
                return make(Outcome.ACCURATE, 0.0, 0.0, 0.0), actual, thrown
            band = (self.ambiguity_factor * truth.kappa * EPS
                    * max(abs(truth_value.quantity), abs(truth_value.threshold), 1e-300))
            ambiguous = truth_value.ambiguous or not (abs(truth_value.quantity - truth_value.threshold) > band)
            return (make(Outcome.AMBIGUOUS if ambiguous else Outcome.WRONG_DECISION, 1.0, detail=score.structural),
                    actual, thrown)

        if score.structural is not None:
            return (make(Outcome.AMBIGUOUS if score.ambiguous else Outcome.STRUCTURAL, detail=score.structural),
                    actual, thrown)

        end_to_end = (truth.end_to_end.compare(actual).error
                      if truth.end_to_end is not None and not isinstance(truth.end_to_end, UndefinedValue)
                      else math.nan)
        normalized = (score.error if operation.kind is OperationKind.CONSISTENCY
                      else score.error / (truth.kappa * EPS))
        return make(Outcome.ACCURATE, score.error, end_to_end, normalized), actual, thrown

    def _score_consensus(self, operation: Operation, frames: list[_FrameTrial], trial: int, stratum: int, home: int):
        contestants = self.contestants
        count = len(contestants)
        result: list[Optional[TrialRecord]] = [None] * count
        outputs: list[Optional[OracleValue]] = [None] * count
        errors: list[Optional[str]] = [None] * count
        applies = [False] * count

        for c, contestant in enumerate(contestants):
            frame_trial = next(f for f in frames if f.frame is contestant.frame)
            try:
                applies[c] = operation.oracle(frame_trial.algorithmic) is not None
            except Exception:
                applies[c] = False
            if not applies[c]:
                continue
            try:
                outputs[c] = operation.invoke(contestant, frame_trial.input)
            except Exception as e:  # noqa: BLE001
                errors[c] = f"{type(e).__name__}: {e}"

        for c, contestant in enumerate(contestants):
            if not applies[c]:
                continue

            def make(outcome, error, detail=None):
                return TrialRecord(trial, stratum, home, outcome, error, math.nan, math.nan, 1.0, error, detail)

            if errors[c] is not None:
                result[c] = make(Outcome.UNEXPECTED_THROW, math.nan, errors[c])
                continue
            group = [d for d in range(count)
                     if applies[d] and (operation.consensus_across_frames or contestants[d].frame is contestant.frame)]
            if len(group) == 1:
                result[c] = make(Outcome.ACCURATE, 0.0)
                continue
            agree = disagree = 0
            for d in group:
                if d == c:
                    continue
                if outputs[d] is None:
                    disagree += 1
                    continue
                if outputs[d].compare(outputs[c]).error == 0.0:
                    agree += 1
                else:
                    disagree += 1
            if 2 * (agree + 1) > len(group):
                result[c] = make(Outcome.ACCURATE, 0.0)
            elif 2 * disagree > len(group):
                result[c] = make(Outcome.STRUCTURAL, 1.0, "disagrees with the majority of the other implementations")
            else:
                result[c] = make(Outcome.AMBIGUOUS, math.nan, "implementations split evenly")
        return result

    # -- running -----------------------------------------------------------------------------------------------------

    def run(self) -> None:
        self._records = {}
        self._generation_failures = 0
        catalog = self.catalog
        contestants = self.contestants
        for o in range(len(catalog)):
            for c in range(len(contestants)):
                self._records[(o, c)] = []

        for trial in range(self.trials):
            stratum, home, _ = self._trial_layout(trial)
            frames = self._prepare_trial(trial)
            if frames is None:
                self._generation_failures += 1
                continue
            for o, operation in enumerate(catalog):
                if operation.kind is OperationKind.CONSENSUS:
                    consensus = self._score_consensus(operation, frames, trial, stratum, home)
                    for c in range(len(contestants)):
                        if consensus[c] is not None:
                            self._records[(o, c)].append(consensus[c])
                    continue
                truths = {id(f.frame): self._compute_truth(operation, f) for f in frames}
                for c, contestant in enumerate(contestants):
                    frame_trial = next(f for f in frames if f.frame is contestant.frame)
                    truth = truths[id(contestant.frame)]
                    if truth.algorithmic is None and not truth.failed:
                        continue
                    record, _, _ = self._score_contestant(operation, contestant, frame_trial, truth, trial, stratum,
                                                          home)
                    self._records[(o, c)].append(record)

        self.print_report()
        if self.csv_path is not None:
            self.write_csv(self.csv_path)

    def records(self) -> dict[tuple[str, str], list[TrialRecord]]:
        """The records of the last run keyed by (operation name, contestant name)."""
        catalog = self.catalog
        contestants = self.contestants
        return {(catalog[o].name, contestants[c].name): r for (o, c), r in self._records.items()}

    def failures(self) -> list[tuple[str, str, _Summary]]:
        """(operation, contestant, summary) for every operation with failures in the last run."""
        out = []
        catalog = self.catalog
        contestants = self.contestants
        for (o, c), recs in self._records.items():
            s = _summarize(recs)
            if s.failures > 0:
                out.append((catalog[o].name, contestants[c].name, s))
        return out

    def replay_trial(self, operation_name: str, trial: int) -> None:
        operation = next((o for o in self.catalog if o.name == operation_name), None)
        if operation is None:
            raise ValueError(f"Unknown operation '{operation_name}'.")
        stratum, home, home_frame = self._trial_layout(trial)
        out = self.out
        out(f"--- Replay [{self.configuration_name}] {self.title}: '{operation_name}', trial {trial} "
            f"(stratum {self.strata[stratum]}, home frame {home_frame.name}, seed {self.trial_seed(trial)}) ---")
        frames = self._prepare_trial(trial)
        if frames is None:
            out("  The problem generator failed for this trial.")
            return
        if operation.kind is OperationKind.CONSENSUS:
            consensus = self._score_consensus(operation, frames, trial, stratum, home)
            for c, contestant in enumerate(self.contestants):
                r = consensus[c]
                out(f"    {contestant.name:<10} " + (f"{r.outcome.value}{'' if r.detail is None else '; ' + r.detail}"
                                                    if r is not None else "not applicable"))
            out("")
            return
        for frame_trial in frames:
            truth = self._compute_truth(operation, frame_trial)
            out(f"  Frame {frame_trial.frame.name}: truth "
                f"{truth.algorithmic.describe() if truth.algorithmic is not None else 'not applicable'}; "
                f"κ = {fmt(truth.kappa)}; transport floor = {fmt(truth.floor / EPS)} eps"
                + (f"; oracle failed: {truth.failure_message}" if truth.failed else ""))
            for contestant in self.contestants:
                if contestant.frame is not frame_trial.frame:
                    continue
                if truth.algorithmic is None and not truth.failed:
                    continue
                record, actual, thrown = self._score_contestant(operation, contestant, frame_trial, truth, trial,
                                                                stratum, home)
                out(f"    {contestant.name:<10} {record.outcome.value:<16} alg {fmt(record.algorithmic / EPS)} eps, "
                    f"e2e {fmt(record.end_to_end / EPS)} eps, normalised {fmt(record.normalized)}"
                    + ("" if record.detail is None else f"; {record.detail}"))
                desc = (f"threw {type(thrown).__name__}: {thrown}" if thrown is not None
                        else (actual.describe() if actual is not None else ""))
                out(f"               actual: {desc}")
        out("")

    def print_coverage(self) -> None:
        """Lists the public members of the covered API types that no operation covers (C# names, compared in
        snake_case against the Python classes)."""
        excluded = {"equals", "get_hash_code", "to_string", "get_type", "deconstruct"}
        members: set[str] = set()
        for t in self.covered_api_types:
            for name, value in vars(t).items():
                if name.startswith("_"):
                    continue
                members.add(name)
        members -= excluded
        covered = {_snake(c) for o in self.catalog for c in o.covers}
        uncovered = sorted(m for m in members if m not in covered)
        unknown = sorted(m for m in covered if m not in members)
        out = self.out
        out(f"--- API coverage of {self.title}: {len(members) - len(uncovered)}/{len(members)} public members covered "
            f"by {len(self.catalog)} operations ---")
        out("    every public member is covered" if not uncovered else f"    not covered: {', '.join(uncovered)}")
        if unknown:
            out(f"    covers naming no public member: {', '.join(unknown)}")
        out("")

    # -- reporting ---------------------------------------------------------------------------------------------------

    def _paired(self, a: list[TrialRecord], b: list[TrialRecord]):
        by_trial = {r.trial: r for r in b}
        wins_a = wins_b = 0
        ok = (Outcome.ACCURATE, Outcome.CORRECT_THROW)
        for ra in a:
            rb = by_trial.get(ra.trial)
            if rb is None:
                continue
            ok_a = ra.outcome in ok
            ok_b = rb.outcome in ok
            fail_a = ra.outcome in _FAILURES
            fail_b = rb.outcome in _FAILURES
            if ok_a and fail_b:
                wins_a += 1
                continue
            if ok_b and fail_a:
                wins_b += 1
                continue
            if ra.outcome is not Outcome.ACCURATE or rb.outcome is not Outcome.ACCURATE:
                continue
            ea, eb = ra.normalized, rb.normalized
            if not math.isfinite(ea) or not math.isfinite(eb):
                continue
            if abs(ea - eb) <= max(self.tie_relative * max(ea, eb), self.tie_absolute):
                continue
            if ea < eb:
                wins_a += 1
            else:
                wins_b += 1
        return wins_a, wins_b, _sign_test_p(wins_a, wins_b)

    @staticmethod
    def _contestant_cell(operation: Operation, s: _Summary) -> str:
        parts = []
        if s.wrong > 0:
            parts.append(f"{s.wrong}w")
        if s.structural > 0:
            parts.append(f"{s.structural}s")
        if s.missing_throw > 0:
            parts.append(f"{s.missing_throw}m")
        if s.unexpected_throw > 0:
            parts.append(f"{s.unexpected_throw}t")
        if s.ambiguous > 0:
            parts.append(f"{s.ambiguous}a")
        if s.oracle_failure > 0:
            parts.append(f"{s.oracle_failure}o")
        counts = "ok" if not parts else " ".join(parts)
        k = operation.kind
        if k is OperationKind.DECISION:
            return f"{f'right {s.accurate + s.correct_throw}/{s.count}':<26} {counts:<12}"
        if k is OperationKind.CONSISTENCY:
            return f"{f'bits med {fmt(s.normalized_median)} max {fmt(s.normalized_max)}':<26} {counts:<12}"
        if k is OperationKind.CONSENSUS:
            return f"{f'agrees {s.accurate}/{s.count}':<26} {counts:<12}"
        return (f"{fmt(s.normalized_median):>7} {fmt(s.normalized_p95):>7} {fmt(s.normalized_max):>7} "
                f"{fmt(s.end_to_end_median / EPS):>7} {counts:<12}")

    def print_report(self) -> None:
        catalog = self.catalog
        contestants = self.contestants
        out = self.out
        name_width, cell_width = 40, 45

        out("")
        out(f"=== {self.title} accuracy [{self.configuration_name}] n={self.dimensions}, {self.trials} trials, "
            f"strata: {', '.join(self.strata)}; home frames: {', '.join(f.name for f in self.home_frames)} ===")
        out("    values: median / p95 / max of the algorithmic error in κ·eps units, then the median end-to-end error "
            "in eps;")
        out("    decisions: right/total; consistency: bit mismatches; w wrong, s structural, m missing throw, t "
            "unexpected throw,")
        out("    a ambiguous, o oracle failure. Paired: X>Y means X is more accurate (sign test p < "
            f"{self.significance}), X≈Y no significant difference.")
        if self._generation_failures > 0:
            out(f"    {self._generation_failures} trials skipped because the problem generator failed.")
        out("")

        header = f"{'Operation':<{name_width}}" + "".join(f"| {c.name:<{cell_width - 2}}" for c in contestants)
        out(header + "| Paired")
        out(f"{'':<{name_width}}" + "".join(f"| {'    med     p95     max     e2e  fails':<{cell_width - 2}}"
                                            for _ in contestants))

        wins = [0] * len(contestants)
        losses = [0] * len(contestants)
        defects: list[str] = []
        group = None
        for o, operation in enumerate(catalog):
            if operation.group != group:
                group = operation.group
                out(f"-- {group}")
            row_sets: list[tuple[str, Callable[[TrialRecord], bool]]] = [("", lambda r: True)]
            if self.print_strata:
                for si, sname in enumerate(self.strata):
                    row_sets.append((f"  [{sname}]", lambda r, si=si: r.stratum == si))
            for label, flt in row_sets:
                line = f"{(operation.name if not label else label):<{name_width}}"
                for c, contestant in enumerate(contestants):
                    summary = _summarize(r for r in self._records[(o, c)] if flt(r))
                    line += f"| {self._contestant_cell(operation, summary):<{cell_width - 2}}"
                    if (not label and summary.count > 0
                            and (summary.failures > 0
                                 or (operation.kind is OperationKind.VALUE
                                     and summary.normalized_p95 > self.defect_threshold)
                                 or (operation.kind is OperationKind.CONSISTENCY and summary.normalized_max > 0))):
                        defects.append(f"{operation.name} / {contestant.name}: {summary.worst_detail} "
                                       f"(replay: replay_trial(\"{operation.name}\", {summary.worst_trial}))")
                if not label:
                    verdicts = []
                    for a in range(len(contestants)):
                        for b in range(a + 1, len(contestants)):
                            wa, wb, p = self._paired(self._records[(o, a)], self._records[(o, b)])
                            na, nb = contestants[a].short_name, contestants[b].short_name
                            if p < self.significance:
                                winner, loser, w, l = (a, b, wa, wb) if wa > wb else (b, a, wb, wa)
                                wins[winner] += 1
                                losses[loser] += 1
                                verdicts.append(f"{contestants[winner].short_name}>{contestants[loser].short_name} "
                                                f"{100 * w // (w + l)}%")
                            else:
                                verdicts.append(f"{na}≈{nb}")
                    line += f"| {'  '.join(verdicts)}"
                out(line)

        out("")
        out("Summary of significant paired results (operations won / lost):")
        for c, contestant in enumerate(contestants):
            out(f"    {contestant.name:<10} won {wins[c]:>3}  lost {losses[c]:>3}")
        out("")
        if not defects:
            out(f"No defect candidates (no failures, p95 ≤ {fmt(self.defect_threshold)} κ·eps, no bit mismatches).")
        else:
            out(f"Defect candidates (failures, p95 > {fmt(self.defect_threshold)} κ·eps, or bit mismatches):")
            for d in defects:
                out(f"    {d}")
        out("")

    def write_csv(self, path: str) -> None:
        write_header = not os.path.exists(path)
        catalog = self.catalog
        contestants = self.contestants

        def num(x: float) -> str:
            return "" if math.isnan(x) else repr(float(x))

        with open(path, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if write_header:
                w.writerow(["evaluator", "configuration", "dimensions", "operation", "group", "kind", "contestant",
                            "stratum", "count", "accurate", "ambiguous", "wrong", "structural", "missing_throw",
                            "unexpected_throw", "correct_throw", "oracle_failure", "normalized_median",
                            "normalized_p95", "normalized_max", "algorithmic_median", "end_to_end_median",
                            "floor_median", "kappa_median", "worst_trial"])
            for o, op in enumerate(catalog):
                for c, contestant in enumerate(contestants):
                    for s in range(-1, len(self.strata)):
                        summary = _summarize(r for r in self._records[(o, c)] if s < 0 or r.stratum == s)
                        w.writerow([self.title, self.configuration_name, self.dimensions, op.name, op.group,
                                    op.kind.value, contestant.name, "all" if s < 0 else self.strata[s], summary.count,
                                    summary.accurate, summary.ambiguous, summary.wrong, summary.structural,
                                    summary.missing_throw, summary.unexpected_throw, summary.correct_throw,
                                    summary.oracle_failure, num(summary.normalized_median),
                                    num(summary.normalized_p95), num(summary.normalized_max),
                                    num(summary.algorithmic_median), num(summary.end_to_end_median),
                                    num(summary.floor_median), num(summary.kappa_median), summary.worst_trial])
