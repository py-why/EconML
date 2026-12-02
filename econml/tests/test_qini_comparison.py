# Copyright (c) PyWhy contributors. All rights reserved.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import norm
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LinearRegression

from econml.validate import DRTester, QiniComparisonResults


def _tester_with_effects(effects):
    tester = DRTester(cate=None, model_propensity=None, model_regression=None)
    tester.dr_val_ = np.asarray(effects).reshape(len(effects), -1)
    tester.treatments = np.arange(tester.dr_val_.shape[1] + 1)
    return tester


def brute_force_qini(outcome, scores, weights):
    i, j = np.triu_indices(len(scores), 1)
    kernel = (outcome[i] - outcome[j]) * np.sign(scores[i] - scores[j]) / 4
    pair_logs = np.log(weights[i]) + np.log(weights[j])
    return np.average(kernel, weights=np.exp(pair_logs - np.max(pair_logs)))


@pytest.mark.parametrize('weights', [
    [1, 1, 1, 1, 1, 1], [0, 1, 2, 3, 5, 4], [0, 1, 1e20, 3, 5, 4], [0, 1, 0, 3, 5, 0],
    [0, 1e-200, 1e200, 1e-200, 1e-200, 1e-200],
])
def test_against_pair_and_delete_one_oracle(weights):
    effects = np.array([1., 3., -2., 2., 0., 1.])
    scores = np.array([1, 2, 2, 1, 3, 4])
    reference = np.array([1, 1, 2, 1, 3, 2])
    weights = np.asarray(weights, dtype=float)
    tester = _tester_with_effects(effects)
    result = tester.compare_qini(scores, reference[:, None], sample_weight=weights, alpha=.2)
    assert isinstance(result, QiniComparisonResults)

    keep = weights > 0
    y, s, r, w = (v[keep] for v in [effects, scores, reference, weights])
    q, baseline = [brute_force_qini(y, ranking, w) for ranking in (s, r)]
    loo = []
    for i in range(len(y)):
        rest = np.arange(len(y)) != i
        loo.append(brute_force_qini(y[rest], s[rest], w[rest]) - brute_force_qini(y[rest], r[rest], w[rest]))
    se = np.std(loo) * np.sqrt(len(y) - 1)
    delta = q - baseline
    margin = norm.isf(.1) * se
    assert_allclose(result.summary().iloc[0], [1, q, baseline, delta, se, delta - margin, delta + margin],
                    atol=1e-14)
    rescaled = tester.compare_qini(scores, reference, sample_weight=weights * 1e80, alpha=.2)
    assert_allclose(rescaled.summary(), result.summary(), atol=1e-14)


@pytest.mark.parametrize(('effects', 'scores', 'reference', 'weights'), [
    ([1e20, 1, 0], [3, 2, 1], [3, 1, 2], [1., 1., 1.]),
    ([2, 5, 1e200, 1, -3, 4, 7], [1, 2, 3, 4, 5, 5, 6], [2, 1, 3, 5, 4, 6, 5],
     [.5, .75, 3., 1.5, 1., 2.5, 4.]),
])
def test_paired_contrast_cancels_shared_extreme_effect(effects, scores, reference, weights):
    y, s, r, w = map(np.asarray, (effects, scores, reference, weights))

    def pair_difference(keep):
        i, j = np.triu_indices(len(keep), 1)
        i, j = keep[i], keep[j]
        rank_difference = np.sign(s[i] - s[j]) - np.sign(r[i] - r[j])
        return np.average((y[i] - y[j]) * rank_difference / 4, weights=w[i] * w[j])

    rows = np.arange(len(y))
    expected = pair_difference(rows)
    loo = [pair_difference(np.delete(rows, i)) for i in rows]
    comparison = _tester_with_effects(y).compare_qini(s, r, sample_weight=w)
    assert comparison.qini[0] == comparison.reference_qini[0]  # Rounded marginal coefficients coincide.
    assert_allclose(comparison.difference, expected)
    assert_allclose(comparison.stderr, np.std(loo) * np.sqrt(len(y) - 1))


def test_order_invariance_and_degeneracies():
    rng = np.random.default_rng(17)
    scores = rng.integers(0, 7, 50)
    reference = rng.integers(0, 7, 50)
    effects = rng.normal(size=50)
    w = rng.uniform(.5, 2., 50)
    tester = _tester_with_effects(effects)
    original = tester.compare_qini(scores, reference, sample_weight=w)
    swapped = tester.compare_qini(reference, scores, sample_weight=w)
    assert_allclose(original.difference, -swapped.difference)
    assert_allclose(original.stderr, swapped.stderr)
    assert_allclose(original.summary().ci_upper, -swapped.summary().ci_lower)

    # Adjacent large integers must retain their distinct ranks.
    large_scores = (1 << 60) + scores
    perm = rng.permutation(len(scores))
    permuted = _tester_with_effects(effects[perm]).compare_qini(
        large_scores[perm], reference[perm], sample_weight=w[perm])
    assert_allclose(original.summary(), permuted.summary(), atol=1e-14)
    assert_array_equal(tester.compare_qini(scores, large_scores).summary().iloc[0, 3:], 0.)
    assert_array_equal(tester.compare_qini(np.zeros(50), reference).qini, 0.)
    constant = _tester_with_effects(np.full(50, 1e200)).compare_qini(scores, reference, alpha=np.nextafter(0., 1.))
    assert_array_equal(constant.summary().iloc[0, 1:], 0.)
    huge = _tester_with_effects(effects * 1e200).compare_qini(scores, reference, sample_weight=w)
    assert_allclose(huge.summary().iloc[:, 1:] / 1e200, original.summary().iloc[:, 1:], atol=1e-14)


def test_cross_fitted_multitreatment_effects():
    rng = np.random.default_rng(421)
    x = rng.uniform(size=3000)
    # Collinear design and noiseless outcomes make regression contrasts exact.
    X = np.column_stack((x, 2 * x, x ** 2))
    d = rng.integers(0, 3, len(x))
    y = x ** 2 + d * (2 * x - 1)
    tester = DRTester(cate=None, model_propensity=DummyClassifier(), model_regression=LinearRegression(), cv=3)
    tester.fit_nuisance(X, d, y)
    scores = pd.DataFrame({1: x, 2: x})
    reference = -scores
    summary = tester.compare_qini(scores, reference).summary()
    assert_array_equal(summary.treatment, [1, 2])
    # For x uniform and tau_k(x) = k(2x - 1), opposite rankings differ by k/3.
    assert_allclose(summary.difference, np.arange(1, 3) / 3, atol=.015)
    assert_allclose(summary.se[1], 2 * summary.se[0])
    pd.testing.assert_frame_equal(summary, tester.compare_qini(scores, reference).summary())
    with pytest.raises(ValueError, match="one column"):
        tester.compare_qini(scores[1], reference)


def test_coverage_with_known_propensity():
    rng = np.random.default_rng(3241)
    covered = 0
    for _ in range(160):
        x = rng.uniform(size=500)
        e = .25 + .5 * x
        d = rng.binomial(1, e)
        tau = 2 * x - 1
        # Oracle nuisance models for Y = x**2 + d*tau + noise.
        effects = tau + (d / e - (1 - d) / (1 - e)) * rng.normal(size=len(x))
        row = _tester_with_effects(effects).compare_qini(x, -x).summary().iloc[0]
        covered += row.ci_lower <= 1 / 3 <= row.ci_upper
    # Monte Carlo SE for 95% coverage is 0.017 across 160 draws.
    assert .89 < covered / 160 < .995


@pytest.mark.parametrize(('change', 'message'), [
    ({'scores': [[1, 2]] * 4}, 'scores'), ({'reference_scores': [1, 2]}, 'reference_scores'),
    ({'sample_weight': np.ones((4, 1))}, 'vector'), ({'sample_weight': [0, 0, 1, 1]}, 'three'),
    ({'sample_weight': [-1, 2, 4, 7]}, 'nonnegative'), ({'sample_weight': [np.nan] * 4}, 'NaN'),
    ({'alpha': 0}, 'alpha'), ({'alpha': 1}, 'alpha'), ({'alpha': [0.05]}, 'alpha'),
    ({'scores': [1, 2, 3, np.inf]}, 'infinity'), ({'reference_scores': [np.nan] * 4}, 'NaN'),
])
def test_invalid_inputs(change, message):
    args = dict(scores=np.arange(4), reference_scores=np.zeros(4))
    args.update(change)
    with pytest.raises(ValueError, match=message):
        _tester_with_effects(np.arange(4)).compare_qini(**args)


def test_requires_nuisance_fit():
    with pytest.raises(ValueError, match="fit_nuisance"):
        DRTester(cate=None, model_propensity=None, model_regression=None).compare_qini([0], [1])
