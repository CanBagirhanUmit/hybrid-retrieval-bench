"""Paired bootstrap comparison of systems on the same queries, with multiple-testing correction."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

# Differences below this are floating-point noise, not a change in ranking.
_TOLERANCE = 1e-12
# Resamples are drawn in blocks so that memory stays bounded on large query sets.
_BLOCK = 500


@dataclass(frozen=True)
class BootstrapResult:
    """Comparison of system B against system A. Positive deltas favour B."""

    mean_delta: float
    ci_low: float
    ci_high: float
    p_value: float
    wins: int
    ties: int
    losses: int
    n_queries: int
    n_resamples: int
    seed: int


def _bootstrap_means(values: np.ndarray, n_resamples: int, seed: int) -> np.ndarray:
    """Means of ``n_resamples`` samples drawn with replacement."""
    rng = np.random.default_rng(seed)
    n = len(values)
    return np.concatenate(
        [
            values[rng.integers(0, n, size=(min(_BLOCK, n_resamples - start), n))].mean(axis=1)
            for start in range(0, n_resamples, _BLOCK)
        ]
    )


def bootstrap_mean_ci(
    scores: Mapping[str, float], n_resamples: int = 5000, seed: int = 42
) -> tuple[float, float]:
    """95% percentile interval for the mean of one system's ``{query_id: score}``."""
    if not scores:
        raise ValueError("no queries to resample")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")
    values = np.array([scores[q] for q in sorted(scores)], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("scores must be finite")
    low, high = np.percentile(_bootstrap_means(values, n_resamples, seed), [2.5, 97.5])
    return float(low), float(high)


def paired_bootstrap_test(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    n_resamples: int = 5000,
    seed: int = 42,
) -> BootstrapResult:
    """Test whether system B differs from system A on ``{query_id: score}`` mappings.

    Queries are resampled with replacement and the mean of ``B - A`` is recomputed each time.
    The interval is the 2.5th to 97.5th percentile of those means. The p-value is twice the
    smaller share of means on either side of zero, so it uses the same distribution as the
    interval. One is added to numerator and denominator, because a finite number of resamples
    cannot support p = 0; the smallest possible value is ``2 / (n_resamples + 1)``.
    """
    if set(scores_a) != set(scores_b):
        raise ValueError(
            f"systems cover different queries: {len(set(scores_a) - set(scores_b))} only in A, "
            f"{len(set(scores_b) - set(scores_a))} only in B"
        )
    if not scores_a:
        raise ValueError("no queries to compare")
    if n_resamples < 1:
        raise ValueError("n_resamples must be at least 1")

    # Sorting makes the result independent of the order of the input mappings.
    query_ids = sorted(scores_a)
    deltas = np.array([scores_b[q] - scores_a[q] for q in query_ids], dtype=np.float64)
    if not np.isfinite(deltas).all():
        raise ValueError("scores must be finite")
    deltas[np.abs(deltas) < _TOLERANCE] = 0.0

    means = _bootstrap_means(deltas, n_resamples, seed)
    means[np.abs(means) < _TOLERANCE] = 0.0

    ci_low, ci_high = np.percentile(means, [2.5, 97.5])
    smaller_tail = min(int((means <= 0).sum()), int((means >= 0).sum()))
    return BootstrapResult(
        mean_delta=float(deltas.mean()),
        ci_low=float(ci_low),
        ci_high=float(ci_high),
        p_value=min(1.0, 2 * (smaller_tail + 1) / (n_resamples + 1)),
        wins=int((deltas > 0).sum()),
        ties=int((deltas == 0).sum()),
        losses=int((deltas < 0).sum()),
        n_queries=len(deltas),
        n_resamples=n_resamples,
        seed=seed,
    )


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Step-down Holm-Bonferroni adjusted p-values, in input order.

    The i-th smallest of m p-values (i from 0) is multiplied by ``m - i``. A running maximum
    keeps the adjusted values in the order of the raw ones, and they are capped at 1. Rejecting
    where the result is at most alpha controls the family-wise error rate at alpha under any
    dependence between the tests.
    """
    p = np.asarray(p_values, dtype=np.float64)
    if p.size == 0:
        return []
    if not ((p >= 0) & (p <= 1)).all():  # also false for NaN
        raise ValueError("p-values must be in [0, 1]")
    order = np.argsort(p, kind="stable")
    stepped = np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1))
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(stepped, 1.0)
    return adjusted.tolist()


@dataclass(frozen=True)
class PairComparison:
    """One member of a family of comparisons. Positive deltas favour ``system``."""

    system: str
    baseline: str
    metric: str
    result: BootstrapResult
    p_adj: float  # Holm-Bonferroni over all pairs of the same call


def compare_system_pairs(
    runs_by_system: Mapping[str, Mapping[str, Mapping[str, float]]],
    pairs: Sequence[tuple[str, str]],
    metric: str = "ndcg@10",
    n_resamples: int = 5000,
    seed: int = 42,
) -> list[PairComparison]:
    """Test every ``(system, baseline)`` pair and correct for the number of pairs.

    ``runs_by_system`` holds per-query metrics, ``{system: {query_id: {metric: value}}}``, as in
    ``EvaluationResult.per_query``. All pairs of one call form one Holm-Bonferroni family, so
    call this once per dataset split with every comparison that will be reported for it.
    """
    if len({frozenset(pair) for pair in pairs}) != len(pairs):
        raise ValueError("pairs must be unique in either direction, or the correction is wrong")
    if any(system == baseline for system, baseline in pairs):
        raise ValueError("a system cannot be compared with itself")
    if unknown := {name for pair in pairs for name in pair} - set(runs_by_system):
        raise KeyError(f"no per-query results for {sorted(unknown)}")

    def scores(system: str) -> dict[str, float]:
        return {q: values[metric] for q, values in runs_by_system[system].items()}

    results = [
        paired_bootstrap_test(scores(baseline), scores(system), n_resamples, seed)
        for system, baseline in pairs
    ]
    adjusted = holm_bonferroni([result.p_value for result in results])
    return [
        PairComparison(system, baseline, metric, result, p_adj)
        for (system, baseline), result, p_adj in zip(pairs, results, adjusted, strict=True)
    ]
