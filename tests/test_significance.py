import numpy as np
import pytest
from scipy import stats

from retrieval_bench.eval.significance import (
    bootstrap_mean_ci,
    compare_system_pairs,
    holm_bonferroni,
    paired_bootstrap_test,
)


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


def test_mean_ci_brackets_the_mean(baseline):
    low, high = bootstrap_mean_ci(as_scores(baseline))
    assert low < baseline.mean() < high
    assert bootstrap_mean_ci(as_scores(np.full(20, 0.4))) == pytest.approx((0.4, 0.4))
    with pytest.raises(ValueError):
        bootstrap_mean_ci({})


@pytest.mark.parametrize(
    ("raw", "adjusted"),
    [
        # 4 * 0.005, 3 * 0.01, 2 * 0.03, and 1 * 0.04 raised to the previous 0.06.
        ([0.01, 0.04, 0.03, 0.005], [0.03, 0.06, 0.06, 0.02]),
        # 3 * 0.01, and 2 * 0.02 = 0.04 also covers 1 * 0.03.
        ([0.01, 0.02, 0.03], [0.03, 0.04, 0.04]),
        ([0.02, 0.02, 0.02], [0.06, 0.06, 0.06]),  # ties share one value
        ([0.5, 0.6, 0.9], [1.0, 1.0, 1.0]),  # capped at 1
        ([0.03], [0.03]),
        ([0.0, 1.0], [0.0, 1.0]),
        ([], []),
    ],
)
def test_holm_bonferroni(raw, adjusted):
    assert holm_bonferroni(raw) == pytest.approx(adjusted)


def test_holm_bonferroni_properties():
    raw = np.random.default_rng(5).uniform(0, 0.2, size=30)
    adjusted = np.array(holm_bonferroni(raw))
    assert (np.diff(adjusted[np.argsort(raw)]) >= 0).all()
    assert (adjusted >= raw).all()
    assert (adjusted <= np.minimum(raw * len(raw), 1.0) + 1e-12).all()  # never above Bonferroni
    order = np.random.default_rng(6).permutation(len(raw))
    assert holm_bonferroni(raw[order]) == pytest.approx(adjusted[order])


@pytest.mark.parametrize("bad", [-0.1, 1.1, float("nan")])
def test_holm_bonferroni_rejects_invalid_p_values(bad):
    with pytest.raises(ValueError):
        holm_bonferroni([0.1, bad])


@pytest.fixture
def per_query(baseline):
    noise = np.random.default_rng(7).normal(0, 0.1, size=200)
    systems = {"base": baseline, "same": baseline, "better": baseline + 0.1 + noise}
    return {
        name: {f"q{i}": {"ndcg@10": float(v), "mrr@10": 0.5} for i, v in enumerate(values)}
        for name, values in systems.items()
    }


def test_compare_system_pairs(per_query, baseline):
    pairs = [("better", "base"), ("same", "base"), ("same", "better")]
    better, same, worse = compare_system_pairs(per_query, pairs, n_resamples=500, seed=1)
    better_scores = {q: v["ndcg@10"] for q, v in per_query["better"].items()}
    expected = paired_bootstrap_test(as_scores(baseline), better_scores, n_resamples=500, seed=1)
    assert (better.system, better.baseline, better.metric) == ("better", "base", "ndcg@10")
    assert better.result == expected  # positive deltas favour the first system of the pair
    assert better.result.mean_delta > 0 > worse.result.mean_delta
    assert (same.result.wins, same.result.ties, same.result.losses) == (0, 200, 0)
    assert [c.p_adj for c in (better, same, worse)] == holm_bonferroni(
        [c.result.p_value for c in (better, same, worse)]
    )
    assert better.p_adj == pytest.approx(3 * 2 / 501)


def test_compare_system_pairs_uses_the_requested_metric(per_query):
    (comparison,) = compare_system_pairs(per_query, [("better", "base")], metric="mrr@10")
    assert comparison.result.mean_delta == 0.0
    assert comparison.p_adj == 1.0
    assert compare_system_pairs(per_query, []) == []


@pytest.mark.parametrize(
    ("pairs", "error"),
    [
        ([("better", "missing")], KeyError),
        ([("base", "base")], ValueError),
        ([("better", "base"), ("better", "base")], ValueError),
        ([("better", "base"), ("base", "better")], ValueError),
    ],
)
def test_compare_system_pairs_invalid_pairs(per_query, pairs, error):
    with pytest.raises(error):
        compare_system_pairs(per_query, pairs)
