# Copyright (c) PyWhy contributors. All rights reserved.
# Licensed under the MIT License.

import numpy as np
import pandas as pd
import unittest
import pytest
import pickle
from unittest.mock import patch
from scipy.optimize import brentq
from scipy.stats import norm
from sklearn.base import clone
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression, LogisticRegression, Lasso
from econml.dml import LinearDML, DML, NonParamDML
from econml.dr import LinearDRLearner, DRLearner
from econml.inference import (BootstrapInference, NormalInferenceResults,
                              EmpiricalInferenceResults, PopulationSummaryResults)
from econml.sklearn_extensions.linear_model import StatsModelsLinearRegression, DebiasedLasso
from econml.utilities import get_feature_names_or_default, get_input_columns


@pytest.mark.parametrize("output_shape", [(), (1,), (2,), (1, 3), (2, 3)])
@pytest.mark.parametrize("zero_scales", ["none", "sample", "column", "all"])
def test_population_mixture_zero_scales(output_shape, zero_scales):
    """Compare mixture intervals to independent per-column CDF root solves.

    A zero standard error must make only the affected outcome/treatment interval
    NaN, preserving valid intervals and output shapes when columns are reordered.
    """
    n_columns = int(np.prod(output_shape))
    mean = np.arange(3 * n_columns, dtype=float).reshape(3, n_columns) + 10
    stderr = np.linspace(.5, 2, 3 * n_columns).reshape(3, n_columns)
    if zero_scales == "sample":
        stderr[1, 0] = 0
    elif zero_scales == "column":
        stderr[:, 0] = 0
    elif zero_scales == "all":
        stderr[:] = 0

    expected = np.full((2, n_columns), np.nan)
    for j in range(n_columns):
        if np.any(stderr[:, j] == 0):
            continue
        for i, alpha in enumerate([.025, .975]):
            bounds = norm.ppf(alpha, loc=mean[:, j], scale=stderr[:, j])
            expected[i, j] = brentq(
                lambda x: np.mean(norm.cdf(x, loc=mean[:, j], scale=stderr[:, j])) - alpha,
                np.min(bounds), np.max(bounds))

    for order in [np.arange(n_columns), np.arange(n_columns)[::-1]]:
        pop = PopulationSummaryResults(
            mean[:, order].reshape((3,) + output_shape),
            stderr[:, order].reshape((3,) + output_shape),
            None, d_t=output_shape[-1] if len(output_shape) == 2 else 1,
            d_y=output_shape[0] if output_shape else 1)
        intervals = pop.conf_int_point(tol=1e-9)
        for i, interval in enumerate(intervals):
            assert interval.shape == (1,) + output_shape
            np.testing.assert_allclose(
                interval.reshape(-1), expected[i, order], atol=1e-6, equal_nan=True)


@pytest.mark.parametrize("output_shape", [(3,), (1, 3)])
@pytest.mark.parametrize("field,value", [
    ("mean", np.nan), ("mean", np.inf), ("mean", -np.inf),
    ("stderr", np.nan), ("stderr", np.inf), ("stderr", -np.inf), ("stderr", -1),
])
def test_population_mixture_invalid_columns(output_shape, field, value):
    """Check that invalid normal parameters leave valid-column intervals unchanged.

    Compare with the valid column evaluated alone and guard PPF calls so invalid
    solver inputs fail promptly rather than allowing a nonterminating iteration.
    """
    mean = np.array([[0., 1., 10.], [0., 2., 12.], [0., 3., 14.]])
    stderr = np.ones_like(mean)
    stderr[:, 0] = 0
    (mean if field == "mean" else stderr)[1, 1] = value
    reference = PopulationSummaryResults(mean[:, 2], stderr[:, 2], None, d_t=1, d_y=1)
    expected = reference.conf_int_point(tol=1e-9)
    original_ppf = norm.ppf

    def checked_ppf(alpha, *, loc, scale):
        # Fail promptly rather than hanging if invalid parameters reach the iterative solver.
        assert np.all(np.isfinite(loc))
        assert np.all(np.isfinite(scale) & (scale > 0))
        return original_ppf(alpha, loc=loc, scale=scale)

    for order in [np.arange(3), np.array([2, 0, 1])]:
        pop = PopulationSummaryResults(
            mean[:, order].reshape((3,) + output_shape),
            stderr[:, order].reshape((3,) + output_shape), None,
            d_t=output_shape[-1] if len(output_shape) == 2 else 1, d_y=output_shape[0])
        with patch("econml.inference._inference.scipy.stats.norm.ppf", side_effect=checked_ppf):
            intervals = pop.conf_int_point(tol=1e-9)
        for interval, bound in zip(intervals, expected):
            assert interval.shape == (1,) + output_shape
            np.testing.assert_allclose(interval.reshape(-1), np.array([np.nan, np.nan, bound.item()])[order])


class TestInference(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        np.random.seed(123)
        # DGP constants
        cls.n = 1000
        cls.d_w = 3
        cls.d_x = 3
        # Generate data
        cls.X = np.random.uniform(0, 1, size=(cls.n, cls.d_x))
        cls.W = np.random.normal(0, 1, size=(cls.n, cls.d_w))
        cls.T = np.random.binomial(1, .5, size=(cls.n,))
        cls.Y = np.random.normal(0, 1, size=(cls.n, ))

    def test_summary(self):
        """Test the inference results summary for continuous treatment estimators."""
        # Test inference results when `cate_feature_names` doesn not exist

        for inference in [BootstrapInference(n_bootstrap_samples=5), 'auto']:
            cate_est = LinearDML(model_t=LinearRegression(), model_y=LinearRegression(),
                                 featurizer=PolynomialFeatures(degree=2,
                                                               include_bias=False)
                                 )
            cate_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            summary_results = cate_est.summary()
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            default_names = get_input_columns(TestInference.X)
            fnames = get_feature_names_or_default(PolynomialFeatures(degree=2,
                                                                     include_bias=False).fit(TestInference.X),
                                                  default_names)
            np.testing.assert_array_equal(coef_rows, fnames)
            intercept_rows = np.asarray(summary_results.tables[1].data)[1:, 0]
            np.testing.assert_array_equal(intercept_rows, ['cate_intercept'])

            cate_est = LinearDML(model_t=LinearRegression(), model_y=LinearRegression(),
                                 featurizer=PolynomialFeatures(degree=2,
                                                               include_bias=False)
                                 )
            cate_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            fnames = ['Q' + str(i) for i in range(TestInference.d_x)]
            summary_results = cate_est.summary(feature_names=fnames)
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            fnames = get_feature_names_or_default(PolynomialFeatures(degree=2,
                                                                     include_bias=False).fit(TestInference.X),
                                                  fnames)
            np.testing.assert_array_equal(coef_rows, fnames)
            cate_est = LinearDML(model_t=LinearRegression(), model_y=LinearRegression(), featurizer=None)
            cate_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            summary_results = cate_est.summary()
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            np.testing.assert_array_equal(coef_rows, ['X' + str(i) for i in range(TestInference.d_x)])

            cate_est = LinearDML(model_t=LinearRegression(), model_y=LinearRegression(), featurizer=None)
            cate_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            fnames = ['Q' + str(i) for i in range(TestInference.d_x)]
            summary_results = cate_est.summary(feature_names=fnames)
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            np.testing.assert_array_equal(coef_rows, fnames)

            cate_est = LinearDML(model_t=LinearRegression(), model_y=LinearRegression(), featurizer=None)
            wrapped_est = self._NoFeatNamesEst(cate_est)
            wrapped_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            summary_results = wrapped_est.summary()
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            np.testing.assert_array_equal(coef_rows, ['X' + str(i) for i in range(TestInference.d_x)])

            cate_est = LinearDML(model_t=LinearRegression(), model_y=LinearRegression(), featurizer=None)
            wrapped_est = self._NoFeatNamesEst(cate_est)
            wrapped_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            fnames = ['Q' + str(i) for i in range(TestInference.d_x)]
            summary_results = wrapped_est.summary(feature_names=fnames)
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            np.testing.assert_array_equal(coef_rows, fnames)

    def test_summary_discrete(self):
        """Test the inference results summary for discrete treatment estimators."""
        # Test inference results when `cate_feature_names` doesn not exist

        for inference in [BootstrapInference(n_bootstrap_samples=5), 'auto']:
            cate_est = LinearDRLearner(model_regression=LinearRegression(), model_propensity=LogisticRegression(),
                                       featurizer=PolynomialFeatures(degree=2,
                                                                     include_bias=False)
                                       )
            cate_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            summary_results = cate_est.summary(T=1)
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            default_names = get_input_columns(TestInference.X)
            fnames = get_feature_names_or_default(PolynomialFeatures(degree=2,
                                                                     include_bias=False).fit(TestInference.X),
                                                  default_names)
            np.testing.assert_array_equal(coef_rows, fnames)
            intercept_rows = np.asarray(summary_results.tables[1].data)[1:, 0]
            np.testing.assert_array_equal(intercept_rows, ['cate_intercept'])

            cate_est = LinearDRLearner(model_regression=LinearRegression(),
                                       model_propensity=LogisticRegression(),
                                       featurizer=PolynomialFeatures(degree=2,
                                                                     include_bias=False)
                                       )
            cate_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            fnames = ['Q' + str(i) for i in range(TestInference.d_x)]
            summary_results = cate_est.summary(T=1, feature_names=fnames)
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            fnames = get_feature_names_or_default(PolynomialFeatures(degree=2,
                                                                     include_bias=False).fit(TestInference.X),
                                                  fnames)
            np.testing.assert_array_equal(coef_rows, fnames)
            cate_est = LinearDRLearner(model_regression=LinearRegression(),
                                       model_propensity=LogisticRegression(), featurizer=None)
            cate_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            summary_results = cate_est.summary(T=1)
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            np.testing.assert_array_equal(coef_rows, ['X' + str(i) for i in range(TestInference.d_x)])

            cate_est = LinearDRLearner(model_regression=LinearRegression(),
                                       model_propensity=LogisticRegression(), featurizer=None)
            cate_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            fnames = ['Q' + str(i) for i in range(TestInference.d_x)]
            summary_results = cate_est.summary(T=1, feature_names=fnames)
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            np.testing.assert_array_equal(coef_rows, fnames)

            cate_est = LinearDRLearner(model_regression=LinearRegression(),
                                       model_propensity=LogisticRegression(), featurizer=None)
            wrapped_est = self._NoFeatNamesEst(cate_est)
            wrapped_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            summary_results = wrapped_est.summary(T=1)
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            np.testing.assert_array_equal(coef_rows, ['X' + str(i) for i in range(TestInference.d_x)])

            cate_est = LinearDRLearner(model_regression=LinearRegression(),
                                       model_propensity=LogisticRegression(), featurizer=None)
            wrapped_est = self._NoFeatNamesEst(cate_est)
            wrapped_est.fit(
                TestInference.Y,
                TestInference.T,
                X=TestInference.X,
                W=TestInference.W,
                inference=inference
            )
            fnames = ['Q' + str(i) for i in range(TestInference.d_x)]
            summary_results = wrapped_est.summary(T=1, feature_names=fnames)
            coef_rows = np.asarray(summary_results.tables[0].data)[1:, 0]
            np.testing.assert_array_equal(coef_rows, fnames)

    def test_degenerate_cases(self):
        """Test that we return the correct values when our distribution doesn't vary."""
        predictions = np.array([[1, 0], [1, 1]])  # first component is always 1
        for inf in [EmpiricalInferenceResults(d_t=1, d_y=2,
                                              pred=np.mean(predictions, axis=0), pred_dist=predictions,
                                              inf_type='coefficient'),
                    NormalInferenceResults(d_t=1, d_y=2,
                                           pred=np.mean(predictions, axis=0), pred_stderr=np.std(predictions, axis=0),
                                           mean_pred_stderr=None,
                                           inf_type='coefficient')]:
            zs = inf.zstat()
            pv = inf.pvalue()
            # test value 0 is less than estimate of 1 and variance is 0, so z score should be inf
            assert np.isposinf(zs[0])
            # predictions in column 1 have nonzero variance, so the zstat should always be some finite value
            assert np.isfinite(zs[1])
            assert pv[0] == 0  # pvalue should be zero when test value is greater or less than all samples

            test_point = np.array([1, 0.5])
            zs = inf.zstat(test_point)
            pv = inf.pvalue(test_point)
            # test value 1 is equal to the estimate of 1 and variance is 0, so z score should be nan
            assert np.isnan(zs[0])
            # predictions in column 1 have nonzero variance, so the zstat should always be some finite value
            assert np.isfinite(zs[1])
            # pvalue is also nan when variance is 0 and the point tested is equal to the point tested
            assert np.isnan(pv[0])
            # pvalue for second column should be greater than zero since some points are on either side
            # of the tested value
            assert 0 < pv[1] <= 1

            test_point = np.array([2, 1])
            zs = inf.zstat(test_point)
            pv = inf.pvalue(test_point)
            # test value 2 is greater than estimate of 1 and variance is 0, so z score should be -inf
            assert np.isneginf(zs[0])
            # predictions in column 1 have nonzero variance, so the zstat should always be some finite value
            assert np.isfinite(zs[1])
            # pvalue is also nan when variance is 0 and the point tested is equal to the point tested
            assert pv[0] == 0  # pvalue should be zero when test value is greater or less than all samples

            pop = PopulationSummaryResults(np.mean(predictions, axis=0).reshape(1, 2), np.std(
                predictions, axis=0).reshape(1, 2), None, d_t=1, d_y=2, alpha=0.05, value=0, decimals=3, tol=0.001)
            pop._print()  # verify that we can access all attributes even in degenerate case
            pop.summary()

    def test_can_summarize(self):
        LinearDML(model_t=LinearRegression(), model_y=LinearRegression()).fit(
            TestInference.Y,
            TestInference.T,
            X=TestInference.X,
            W=TestInference.W
        ).summary()

        LinearDRLearner(model_regression=LinearRegression(),
                        model_propensity=LogisticRegression(), fit_cate_intercept=False).fit(
            TestInference.Y,
            TestInference.T > 0,
            X=TestInference.X,
            W=TestInference.W,
            inference=BootstrapInference(5)
        ).summary(1)

    def test_alpha(self):
        Y, T, X, W = TestInference.Y, TestInference.T, TestInference.X, TestInference.W
        est = LinearDML(model_y=LinearRegression(), model_t=LinearRegression())
        est.fit(Y, T, X=X, W=W)

        # ensure alpha is passed
        lb, ub = est.const_marginal_ate_interval(X, alpha=1)
        assert (lb == ub).all()

        lb, ub = est.const_marginal_ate_interval(X)
        assert (lb != ub).all()

    def test_inference_with_none_stderr(self):
        Y, T, X, W = TestInference.Y, TestInference.T, TestInference.X, TestInference.W
        est = DML(model_y=LinearRegression(),
                  model_t=LinearRegression(),
                  model_final=Lasso(alpha=0.1, fit_intercept=False),
                  featurizer=PolynomialFeatures(degree=1, include_bias=False),
                  random_state=123)
        est.fit(Y, T, X=X, W=W)
        est.summary()
        est.coef__inference().summary_frame()
        est.intercept__inference().summary_frame()
        est.effect_inference(X).summary_frame()
        est.effect_inference(X).population_summary()
        est.const_marginal_effect_inference(X).summary_frame()
        est.marginal_effect_inference(T, X).summary_frame()

        est = NonParamDML(model_y=LinearRegression(),
                          model_t=LinearRegression(),
                          model_final=LinearRegression(fit_intercept=False),
                          featurizer=PolynomialFeatures(degree=1, include_bias=False),
                          random_state=123)
        est.fit(Y, T, X=X, W=W)
        est.effect_inference(X).summary_frame()
        est.effect_inference(X).population_summary()
        est.const_marginal_effect_inference(X).summary_frame()
        est.marginal_effect_inference(T, X).summary_frame()

        est = DRLearner(model_regression=LinearRegression(),
                        model_propensity=LogisticRegression(),
                        model_final=LinearRegression())
        est.fit(Y, T, X=X, W=W)
        est.effect_inference(X).summary_frame()
        est.effect_inference(X).population_summary()
        est.const_marginal_effect_inference(X).summary_frame()
        est.marginal_effect_inference(T, X).summary_frame()

    def test_auto_inference(self):
        Y, T, X, W = TestInference.Y, TestInference.T, TestInference.X, TestInference.W
        est = DRLearner(model_regression=LinearRegression(),
                        model_propensity=LogisticRegression(),
                        model_final=StatsModelsLinearRegression())
        est.fit(Y, T, X=X, W=W)
        est.effect_inference(X).summary_frame()
        est.effect_inference(X).population_summary()
        est.const_marginal_effect_inference(X).summary_frame()
        est.marginal_effect_inference(T, X).summary_frame()
        est = DRLearner(model_regression=LinearRegression(),
                        model_propensity=LogisticRegression(),
                        model_final=LinearRegression(),
                        multitask_model_final=True)
        est.fit(Y, T, X=X, W=W)
        with pytest.raises(AttributeError):
            est.effect_inference(X)

        est = DML(model_y=LinearRegression(),
                  model_t=LinearRegression(),
                  model_final=StatsModelsLinearRegression(fit_intercept=False),
                  random_state=123)
        est.fit(Y, T, X=X, W=W)
        est.summary()
        est.coef__inference().summary_frame()
        assert est.coef__inference().stderr is not None
        est.intercept__inference().summary_frame()
        assert est.intercept__inference().stderr is not None
        est.effect_inference(X).summary_frame()
        assert est.effect_inference(X).stderr is not None
        est.effect_inference(X).population_summary()
        est.const_marginal_effect_inference(X).summary_frame()
        assert est.const_marginal_effect_inference(X).stderr is not None
        est.marginal_effect_inference(T, X).summary_frame()
        assert est.marginal_effect_inference(T, X).stderr is not None

        est = NonParamDML(model_y=LinearRegression(),
                          model_t=LinearRegression(),
                          model_final=DebiasedLasso(),
                          random_state=123)
        est.fit(Y, T, X=X, W=W)
        est.effect_inference(X).summary_frame()
        assert est.effect_inference(X).stderr is not None
        est.effect_inference(X).population_summary()
        est.const_marginal_effect_inference(X).summary_frame()
        assert est.const_marginal_effect_inference(X).stderr is not None
        est.marginal_effect_inference(T, X).summary_frame()
        assert est.marginal_effect_inference(T, X).stderr is not None

    def test_pickle_inferenceresult(self):
        Y, T, X, W = TestInference.Y, TestInference.T, TestInference.X, TestInference.W
        est = DML(model_y=LinearRegression(),
                  model_t=LinearRegression(),
                  model_final=Lasso(alpha=0.1, fit_intercept=False),
                  featurizer=PolynomialFeatures(degree=1, include_bias=False),
                  random_state=123)
        est.fit(Y, T, X=X, W=W)
        effect_inf = est.effect_inference(X)
        pickle.dumps(effect_inf)

    def test_mean_pred_stderr(self):
        """Test that mean_pred_stderr is not None when estimator's final stage is linear."""
        Y, T, X, W = TestInference.Y, TestInference.T, TestInference.X, TestInference.W
        ests = [LinearDML(model_t=LinearRegression(), model_y=LinearRegression(),
                          featurizer=PolynomialFeatures(degree=2,
                                                        include_bias=False)
                          ),
                LinearDRLearner(model_regression=LinearRegression(), model_propensity=LogisticRegression(),
                                featurizer=PolynomialFeatures(degree=2,
                                                              include_bias=False)
                                )]
        for est in ests:
            est.fit(Y, T, X=X, W=W)
            assert est.const_marginal_effect_inference(X).population_summary().mean_pred_stderr is not None
            # only is not None when T1 is a constant or a list of constant
            assert est.effect_inference(X).population_summary().mean_pred_stderr is not None
            if est.__class__.__name__ == "LinearDRLearner":
                assert est.coef__inference(T=1).mean_pred_stderr is None
            else:
                assert est.coef__inference().mean_pred_stderr is None

    def test_isolate_inferenceresult_from_estimator(self):
        Y, T, X, W = TestInference.Y, TestInference.T, TestInference.X, TestInference.W
        est = LinearDML().fit(Y, T, X=X, W=W)
        coef = est.coef_
        inf = est.coef__inference()
        inf.pred[0] = .5
        new_coef = est.coef_
        np.testing.assert_array_equal(coef, new_coef)

    def test_translate(self):
        Y, T, X, W = TestInference.Y, TestInference.T, TestInference.X, TestInference.W
        for offset in [10, pd.Series(np.arange(TestInference.X.shape[0]))]:
            for inf in ['auto', BootstrapInference(n_bootstrap_samples=5)]:
                est = LinearDML().fit(Y, T, X=X, W=W, inference=inf)
                inf = est.const_marginal_effect_inference(X)
                pred, bounds, _summary = inf.point_estimate, inf.conf_int(), inf.summary_frame()
                inf.translate(offset)
                pred2, bounds2, _summary2 = inf.point_estimate, inf.conf_int(), inf.summary_frame()
                np.testing.assert_array_equal(pred + offset, pred2)
                np.testing.assert_array_almost_equal(bounds[0] + offset, bounds2[0])
                np.testing.assert_array_almost_equal(bounds[1] + offset, bounds2[1])

    def test_scale(self):
        Y, T, X, W = TestInference.Y, TestInference.T, TestInference.X, TestInference.W
        for factor in [10, pd.Series(np.arange(TestInference.X.shape[0]))]:
            for inf in ['auto', BootstrapInference(n_bootstrap_samples=5)]:
                est = LinearDML().fit(Y, T, X=X, W=W, inference=inf)
                inf = est.const_marginal_effect_inference(X)
                pred, bounds, _summary = inf.point_estimate, inf.conf_int(), inf.summary_frame()
                inf.scale(factor)
                pred2, bounds2, _summary2 = inf.point_estimate, inf.conf_int(), inf.summary_frame()
                np.testing.assert_array_equal(pred * factor, pred2)
                np.testing.assert_array_almost_equal(bounds[0] * factor, bounds2[0])
                np.testing.assert_array_almost_equal(bounds[1] * factor, bounds2[1])

    def test_scale_population_summary(self):
        Y, T, X, W = TestInference.Y, TestInference.T, TestInference.X, TestInference.W
        Y2 = np.column_stack([Y, 2 * Y])
        row_factor = np.arange(1, X.shape[0] + 1)
        for y, row_factors in [(Y, row_factor), (Y2, row_factor.reshape(-1, 1))]:
            est = LinearDML().fit(y, T, X=X, W=W)
            for get_inf in [lambda: est.effect_inference(X), lambda: est.const_marginal_effect_inference(X)]:
                # the exact standard error of the mean has no sample axis and scales with a constant factor
                inf = get_inf()
                summ = inf.population_summary()
                stderr_mean, ci_mean = summ.stderr_mean, summ.conf_int_mean()
                inf.scale(-10)
                summ2 = inf.population_summary()
                assert np.shape(summ2.stderr_mean) == np.shape(stderr_mean)
                np.testing.assert_allclose(summ2.stderr_mean, 10 * stderr_mean)
                np.testing.assert_allclose(summ2.conf_int_mean()[0], -10 * ci_mean[1])
                np.testing.assert_allclose(summ2.conf_int_mean()[1], -10 * ci_mean[0])
                assert "conservative" not in str(summ2)

                # it is not known for a factor that varies by sample, so the conservative bound is used
                inf = get_inf()
                inf.scale(row_factors)
                summ2 = inf.population_summary()
                assert inf.mean_pred_stderr is None
                assert np.shape(summ2.stderr_mean) == np.shape(stderr_mean)
                np.testing.assert_allclose(summ2.stderr_mean, np.sqrt(np.mean(inf.stderr**2, axis=0)))
                assert "conservative" in str(summ2)

    class _NoFeatNamesEst:
        def __init__(self, cate_est):
            self.cate_est = clone(cate_est, safe=False)

        def __getattr__(self, name):
            if name != 'cate_feature_names':
                return getattr(self.cate_est, name)
            else:
                return self.__getattribute__(name)


@pytest.mark.parametrize("d_t,d_y", [(None, 1), (None, 2), (1, 1), (1, 2), (2, 1), (2, 2)])
@pytest.mark.parametrize("has_stderr", [False, True])
def test_population_summary_rendering(d_t, d_y, has_stderr):
    pred_shape = (4,) + ((d_y,) if d_y > 1 else ()) + ((d_t,) if d_t and d_t > 1 else ())
    pred = np.arange(1, np.prod(pred_shape) + 1, dtype=float).reshape(pred_shape)
    pred_stderr = np.full_like(pred, 0.5) if has_stderr else None
    population = PopulationSummaryResults(pred, pred_stderr, None, d_t=d_t, d_y=d_y)
    summary = population.summary()

    expected_headers = ['mean_point']
    if has_stderr:
        expected_headers += ['stderr_mean', 'zstat', 'pvalue', 'ci_mean_lower', 'ci_mean_upper']
    if d_y > 1 or (d_t and d_t > 1):
        expected_headers.insert(0, '')
    assert summary.tables[0].data[0] == expected_headers
    assert len(summary.tables) == (3 if has_stderr else 2)
    for table in summary.tables:
        assert all(len(row) == len(table.data[0]) for row in table.data)

    for rendered in [summary.as_text(), summary.as_html(), summary.as_csv(), summary.as_latex(),
                     str(population), population._repr_html_()]:
        rendered = rendered.replace(r'\_', '_')
        assert 'mean_point' in rendered
        assert ('stderr_mean' in rendered) == has_stderr
