# Copyright (c) PyWhy contributors. All rights reserved.
# Licensed under the MIT License.

import unittest

import numpy as np
from numpy.testing import assert_allclose
from scipy.special import softmax
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import StratifiedKFold

from econml.policy import policy_value_difference
from econml.validate import DRTester
from econml.validate.utils import calculate_dr_outcomes


class TestPolicyValueDifference(unittest.TestCase):
    def test_action_indices_and_probabilities(self):
        effects = np.array([[1, 6], [2, 5], [3, 4], [4, 3]])
        target = [0, 1, 2, 1]
        reference = [1, 2, 1, 0]
        # On the third observation the policies choose different active arms.
        gains = np.array([-1, -3, 1, 4])
        estimate = gains.mean()
        stderr = gains.std(ddof=1) / 2

        for pi in [target, np.eye(3)[target]]:
            for pi_ref in [reference, np.eye(3)[reference]]:
                result = policy_value_difference(effects, pi, pi_ref)
                assert_allclose(result.point_estimate, estimate)
                assert_allclose(result.stderr, stderr)
                assert_allclose(result.conf_int(alpha=0.2), estimate + norm.ppf([0.1, 0.9]) * stderr)

        # Mixing both policies with the same policy scales their difference.
        common = np.full((4, 3), 1 / 3)
        pi = 0.25 * np.eye(3)[target] + 0.75 * common
        pi_ref = 0.25 * np.eye(3)[reference] + 0.75 * common
        mixed = policy_value_difference(effects, pi, pi_ref)
        assert_allclose(mixed.point_estimate, 0.25 * estimate)
        assert_allclose(mixed.stderr, 0.25 * stderr)
        reverse = policy_value_difference(effects, pi_ref, pi)
        assert_allclose(reverse.conf_int(), -np.array(mixed.conf_int())[::-1])

    def test_paired_inference(self):
        shared_noise = np.array([1e3, -1e3, 50, -75])
        effects = np.column_stack((shared_noise + 2, shared_noise))
        result = policy_value_difference(effects, [1] * 4, [2] * 4)
        self.assertEqual(result.point_estimate, 2)
        self.assertEqual(result.stderr, 0)
        assert_allclose(result.conf_int(), (2, 2))

        pi = np.tile([0.3, 0.3, 0.4], (4, 1))
        identical = policy_value_difference(effects, pi, pi.copy(), sample_weight=[10, 3, 0, 1])
        self.assertEqual(identical.point_estimate, 0)
        self.assertEqual(identical.stderr, 0)
        self.assertEqual(identical.conf_int(), (0, 0))

    def test_target_population_weights(self):
        gains = np.array([-1., 2., 10., -3., 2.])
        weights = np.array([1., 0., 2., 4., 1.])
        keep = weights > 0
        mean = np.average(gains, weights=weights)
        influence = weights[keep] * (gains[keep] - mean) / weights[keep].mean()
        se = influence.std(ddof=1) / np.sqrt(keep.sum())
        for factor in [1.0, 1e-200, 1e300]:
            result = policy_value_difference(gains, np.ones(5), np.zeros(5), sample_weight=factor * weights)
            assert_allclose([result.point_estimate, result.stderr], [mean, se])
        result = policy_value_difference(gains[keep, None], np.ones(4), np.zeros(4), sample_weight=weights[keep])
        assert_allclose([result.point_estimate, result.stderr], [mean, se])

        uniform = policy_value_difference(gains[:, None], np.ones(5), np.zeros(5), sample_weight=np.ones(5))
        unweighted = policy_value_difference(gains, np.ones(5), np.zeros(5))
        assert_allclose(uniform.conf_int(), unweighted.conf_int())

    def test_large_and_small_contributing_effects(self):
        # The excluded row would overflow if its gain were computed before weighting.
        effects = [[1., 2.], [2., 0.], [1.6e308, -1.6e308]]
        excluded = policy_value_difference(effects, [1, 1, 1], [0, 0, 2], sample_weight=[1, 1, 0])
        assert_allclose([excluded.point_estimate, excluded.stderr], [1.5, .5])

        # Keep both the ordinary and influence-function norms in outcome units.
        # A huge irrelevant arm must not erase tiny but representable gains.
        for scale in [1e170, 1e-250]:
            effects = [[scale, 1e308], [2 * scale, -1e308]]
            result = policy_value_difference(effects, [1, 1], [0, 0])
            assert_allclose(np.array([result.point_estimate, result.stderr]) / scale, [1.5, .5])

        # Each gain exceeds float64 capacity before its population weight is applied.
        effects = [[1e308, -1e308], [-1e308, 1e308], [0, 0], [0, 0]]
        result = policy_value_difference(effects, [1] * 4, [2] * 4)
        assert_allclose(result.point_estimate, 0)
        assert_allclose(result.stderr / 1e308, np.sqrt(2 / 3))

    def test_invalid_scores_and_policies(self):
        target = [0, 1]
        for scores in [[], [0], np.empty((2, 0)), [[1, np.nan], [2, 3]], np.ones((2, 1, 1))]:
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                policy_value_difference(scores, target, target)
        invalid = [
            [0], [0, -1], [1, 2], [0, 0.5], [np.inf, 1], [[1], [0]],
            [[1, 1], [0, 1]], [[-0.1, 1.1], [0.8, 0.2]], [[np.nan, 0], [0.5, 0.5]],
        ]
        for policy in invalid:
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                policy_value_difference([1, 2], policy, target)
            with self.subTest(reference=policy), self.assertRaises(ValueError):
                policy_value_difference([1, 2], target, policy)
        for weights in [0, [1], [[1], [2]], [-1, 1], [1, np.nan], [1, np.inf], [0, 0], [1, 0]]:
            with self.subTest(weights=weights), self.assertRaises(ValueError):
                policy_value_difference([1, 2], target, target, sample_weight=weights)

    @staticmethod
    def _observations(rng, n):
        x = rng.uniform(-1, 1, n)
        prop = softmax(np.column_stack((np.zeros(n), x, -x)), axis=1)
        t = (rng.uniform(size=(n, 1)) > np.cumsum(prop[:, :-1], axis=1)).sum(axis=1)
        baseline = 2 * x + x ** 2
        outcomes = np.column_stack((baseline, baseline + x, baseline - x))
        y = outcomes[np.arange(n), t] + rng.normal(size=n)
        policy = np.column_stack((np.full(n, 0.2), 0.8 * (x >= 0), 0.8 * (x < 0)))
        return x, t, y, prop, outcomes, policy

    def test_cross_fitted_drtester(self):
        x, t, y, _, _, policy = self._observations(np.random.default_rng(127), 1500)
        features = np.column_stack((x, x ** 2, 2 * x))
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=34)
        tester = DRTester(model_regression=LinearRegression(), model_propensity=LogisticRegression(), cate=None, cv=cv)
        estimates = []
        for _ in range(2):
            tester.fit_nuisance(features, t, y)
            result = policy_value_difference(tester.dr_val_, policy, np.zeros_like(t))
            estimates.append(result.point_estimate)
            self.assertLess(abs(result.point_estimate - 0.4), 4 * result.stderr)
        self.assertEqual(*estimates)

    def test_three_arm_coverage_and_convergence(self):
        # E[0.8 |X|] = 0.4. Weighting by 1 + |X| changes the target to 4 / 9.
        rng = np.random.default_rng(6182)
        rmse = []
        for n in [300, 2400]:
            errors, covered = [], []
            for _ in range(160):
                x, t, y, prop, outcomes, policy = self._observations(rng, n)
                effects = calculate_dr_outcomes(t, y, outcomes, prop)
                result = policy_value_difference(effects, policy, np.zeros(n), sample_weight=1 + abs(x))
                lower, upper = result.conf_int()
                errors.append(result.point_estimate - 4 / 9)
                covered.append(lower <= 4 / 9 <= upper)
            rmse.append(np.sqrt(np.mean(np.square(errors))))
            self.assertLess(abs(np.mean(covered) - 0.95), 0.065)
        self.assertLess(rmse[1], 0.55 * rmse[0])
