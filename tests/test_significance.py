import numpy as np
import pytest
from scipy import stats

from retrieval_bench.eval.significance import paired_bootstrap_test


def as_scores(values):
    return {f"q{i}": float(v) for i, v in enumerate(values)}


@pytest.fixture
def baseline():
    return np.random.default_rng(0).uniform(0.2, 0.7, size=200)


def test_identical_systems(baseline):
    result = paired_bootstrap_test(as_scores(baseline), as_scores(baseline))
    assert (result.mean_delta, result.ci_low, result.ci_high) == (0.0, 0.0, 0.0)
    assert result.p_value == 1.0
    assert (result.wins, result.ties, result.losses) == (0, 200, 0)


def test_better_system(baseline):
    better = baseline + np.random.default_rng(1).normal(0.1, 0.1, size=200)
    result = paired_bootstrap_test(as_scores(baseline), as_scores(better))
    assert result.mean_delta == pytest.approx((better - baseline).mean())
    assert 0 < result.ci_low < result.mean_delta < result.ci_high
    assert result.p_value == pytest.approx(2 / 5001)  # smallest value 5000 resamples allow
    assert result.wins > result.losses


def test_swapping_systems_flips_the_sign(baseline):
    better = baseline + 0.1
    result = paired_bootstrap_test(as_scores(better), as_scores(baseline))
    assert result.mean_delta == pytest.approx(-0.1)
    assert result.ci_high < 0
    assert (result.wins, result.losses) == (0, 200)


def test_noise_is_not_significant():
    # Deltas are symmetric around zero by construction.
    deltas = np.concatenate([np.full(50, 0.1), np.full(50, -0.1)])
    result = paired_bootstrap_test(as_scores(np.full(100, 0.5)), as_scores(0.5 + deltas))
    assert result.ci_low < 0 < result.ci_high
    assert result.p_value > 0.5
    assert (result.wins, result.ties, result.losses) == (50, 0, 50)


def test_agrees_with_scipy(baseline):
    deltas = np.random.default_rng(2).normal(0.015, 0.1, size=200)
    result = paired_bootstrap_test(as_scores(baseline), as_scores(baseline + deltas))
    expected = stats.bootstrap(
        (deltas,), np.mean, n_resamples=5000, method="percentile", rng=np.random.default_rng(3)
    ).confidence_interval
    assert result.ci_low == pytest.approx(expected.low, abs=0.002)
    assert result.ci_high == pytest.approx(expected.high, abs=0.002)
    assert result.p_value == pytest.approx(stats.ttest_1samp(deltas, 0).pvalue, abs=0.03)


def test_seed_makes_the_result_reproducible(baseline):
    a = as_scores(baseline)
    b = as_scores(baseline + np.random.default_rng(4).normal(0, 0.1, size=200))
    result = paired_bootstrap_test(a, b, seed=7)
    assert result == paired_bootstrap_test(a, b, seed=7)
    assert result == paired_bootstrap_test(a, dict(reversed(b.items())), seed=7)
    assert result.ci_low != paired_bootstrap_test(a, b, seed=8).ci_low


def test_floating_point_noise_counts_as_a_tie():
    result = paired_bootstrap_test({"q": 0.3}, {"q": 0.1 + 0.2})
    assert (result.wins, result.ties, result.losses) == (0, 1, 0)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ({"q1": 0.1, "q2": 0.2}, {"q1": 0.1, "q3": 0.2}),
        ({"q1": 0.1, "q2": 0.2}, {"q1": 0.1}),
        ({}, {}),
        ({"q1": float("nan")}, {"q1": 0.1}),
    ],
)
def test_invalid_input(a, b):
    with pytest.raises(ValueError):
        paired_bootstrap_test(a, b)
