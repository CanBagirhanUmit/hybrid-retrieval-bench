"""Paired bootstrap comparison of two systems on the same queries."""

from collections.abc import Mapping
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

    rng = np.random.default_rng(seed)
    n = len(deltas)
    means = np.concatenate(
        [
            deltas[rng.integers(0, n, size=(min(_BLOCK, n_resamples - start), n))].mean(axis=1)
            for start in range(0, n_resamples, _BLOCK)
        ]
    )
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
        n_queries=n,
        n_resamples=n_resamples,
        seed=seed,
    )
